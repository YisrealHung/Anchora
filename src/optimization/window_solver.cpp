// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/window_solver.hpp"

#include "tangent.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <ceres/rotation.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace anchora {

int WindowSolver::addPose(Vector6d* pose, bool constant) {
  poses_.push_back(pose);
  column_.push_back(constant ? -1 : variable_poses_++);
  return static_cast<int>(poses_.size()) - 1;
}

void WindowSolver::setPrior(const MarginalizationPrior* prior, std::vector<int> poses) {
  prior_ = prior;
  prior_poses_ = std::move(poses);
}

double WindowSolver::weight(double s) const { return s > huber_ * huber_ ? huber_ / std::sqrt(s) : 1.0; }

double WindowSolver::loss(double s) const {
  return s > huber_ * huber_ ? 2.0 * huber_ * std::sqrt(s) - huber_ * huber_ : s;
}

Eigen::VectorXd WindowSolver::priorResidual(const std::vector<State>& pose, Eigen::MatrixXd* J) const {
  Eigen::VectorXd dx(prior_->x0.size());
  if (J) *J = prior_->J;
  for (size_t i = 0; i < prior_poses_.size(); ++i) {
    const auto k = static_cast<Eigen::Index>(6 * i);
    const State& T = pose[static_cast<size_t>(prior_poses_[i])];
    const Vector6d x0 = prior_->x0.segment<6>(k);
    Eigen::Matrix3d R0;
    ceres::AngleAxisToRotationMatrix(x0.data(), R0.data());
    const Eigen::Matrix3d relative = T.R * R0.transpose();
    Eigen::Vector3d w;
    ceres::RotationMatrixToAngleAxis(relative.data(), w.data());
    dx.segment<3>(k) = w;
    dx.segment<3>(k + 3) = T.t - x0.tail<3>();
    if (J) J->middleCols(k, 3) = prior_->J.middleCols(k, 3) * leftJacobianInverse(w);
  }
  return prior_->J * dx + prior_->r0;
}

double WindowSolver::cost(const std::vector<State>& pose, const std::vector<Eigen::Vector3d>& X) const {
  double sum = 0.0;
  for (size_t i = 0; i < X.size(); ++i) {
    const Point& p = points_[i];
    if (p.has_prior) {
      const Eigen::Vector3d d = X[i] - p.prior_position;
      sum += d.dot(p.prior_information * d);
    }
    for (const View& v : p.views) {
      const State& T = pose[static_cast<size_t>(v.pose)];
      Eigen::Vector3d q = T.R * X[i] + T.t;
      double focal = focal_;
      if (v.camera > 0) {
        const RigCamera& camera = rig_->cameras[static_cast<size_t>(v.camera)];
        q = camera.cam_from_ref.apply(q);
        focal = camera.focal_px;
      }
      if (q.z() < 1e-6) {
        sum += 1e6;
        continue;
      }
      const double r0 = focal * (q.x() / q.z() - v.x), r1 = focal * (q.y() / q.z() - v.y);
      sum += loss(r0 * r0 + r1 * r1);
      if (v.inv_sigma > 0.0) {
        const double r = (q.z() - v.depth) * v.inv_sigma;
        sum += loss(r * r);
      }
    }
  }
  if (prior_) sum += priorResidual(pose, nullptr).squaredNorm();
  return 0.5 * sum;
}

WindowSolver::Summary WindowSolver::solve(int max_iterations) {
  Summary summary;
  std::vector<State> pose(poses_.size()), next;
  for (size_t i = 0; i < pose.size(); ++i) {
    ceres::AngleAxisToRotationMatrix(poses_[i]->data(), pose[i].R.data());
    pose[i].t = poses_[i]->tail<3>();
  }
  std::vector<Eigen::Vector3d> X(points_.size()), X_next;
  size_t total = 0;
  for (size_t i = 0; i < X.size(); ++i) X[i] = *points_[i].position, total += points_[i].views.size();
  const Eigen::Index dim = 6 * variable_poses_;
  Eigen::MatrixXd H(dim, dim), S(dim, dim);
  Eigen::VectorXd b(dim), rhs(dim);
  std::vector<Eigen::Matrix3d> Hll(X.size()), inverse(X.size());
  std::vector<Eigen::Vector3d> bl(X.size());
  std::vector<Eigen::Matrix<double, 6, 3>> W(total);
  std::vector<int> column(total);
  double c = cost(pose, X), lambda = 1e-6;
  summary.initial_cost = c;
  bool linearize = true;
  int iteration = 0;
  for (; iteration < max_iterations; ++iteration) {
    if (linearize) {
      H.setZero();
      b.setZero();
      size_t at = 0;
      for (size_t i = 0; i < X.size(); ++i) {
        const Point& p = points_[i];
        Hll[i].setZero();
        bl[i].setZero();
        if (p.has_prior) {
          Hll[i] += p.prior_information;
          bl[i] += p.prior_information * (X[i] - p.prior_position);
        }
        for (const View& v : p.views) {
          const size_t k = at++;
          const State& T = pose[static_cast<size_t>(v.pose)];
          const Eigen::Vector3d RX = T.R * X[i];
          const RigCamera* const camera = v.camera > 0 ? &rig_->cameras[static_cast<size_t>(v.camera)] : nullptr;
          const Eigen::Vector3d q = camera ? camera->cam_from_ref.apply(RX + T.t) : Eigen::Vector3d(RX + T.t);
          const double focal = camera ? camera->focal_px : focal_;
          const int col = column_[static_cast<size_t>(v.pose)];
          column[k] = col;
          const double iz = 1.0 / std::max(q.z(), 1e-6), x = q.x() * iz, y = q.y() * iz;
          const double r0 = focal * (x - v.x), r1 = focal * (y - v.y);
          const double w = weight(r0 * r0 + r1 * r1), a = focal * iz;
          // Information of q: w * Jq^T Jq with Jq = a [1 0 -x; 0 1 -y].
          Eigen::Matrix3d Q;
          const double wa = w * a * a;
          Q << wa, 0.0, -wa * x, 0.0, wa, -wa * y, -wa * x, -wa * y, wa * (x * x + y * y);
          Eigen::Vector3d g(w * a * r0, w * a * r1, -w * a * (x * r0 + y * r1));
          if (v.inv_sigma > 0.0) {
            const double r = (q.z() - v.depth) * v.inv_sigma, wd = weight(r * r);
            Q(2, 2) += wd * v.inv_sigma * v.inv_sigma;
            g.z() += wd * v.inv_sigma * r;
          }
          if (camera) {  // from this camera's axes to those of the reference, whose pose is solved for
            const Eigen::Matrix3d& C = camera->cam_from_ref.R;
            Q = (C.transpose() * Q * C).eval();
            g = (C.transpose() * g).eval();
          }
          const Eigen::Matrix3d QR = Q * T.R;
          if (!p.constant) {
            Hll[i].noalias() += T.R.transpose() * QR;
            bl[i].noalias() += T.R.transpose() * g;
          }
          if (col < 0) continue;
          const Eigen::Matrix3d K = skew(RX);  // dq/dw = -K, so its transpose is K
          Eigen::Matrix<double, 6, 6> h;
          const Eigen::Matrix3d KQ = K * Q;
          h.topLeftCorner<3, 3>().noalias() = -KQ * K;
          h.topRightCorner<3, 3>() = KQ;
          h.bottomLeftCorner<3, 3>() = KQ.transpose();
          h.bottomRightCorner<3, 3>() = Q;
          H.block<6, 6>(6 * col, 6 * col) += h;
          b.segment<3>(6 * col) += K * g;
          b.segment<3>(6 * col + 3) += g;
          W[k].topRows<3>().noalias() = K * QR;
          W[k].bottomRows<3>() = QR;
        }
      }
      if (prior_) {
        Eigen::MatrixXd J;
        const Eigen::VectorXd r = priorResidual(pose, &J);
        Eigen::MatrixXd full = Eigen::MatrixXd::Zero(J.rows(), dim);
        for (size_t i = 0; i < prior_poses_.size(); ++i) {
          const int col = column_[static_cast<size_t>(prior_poses_[i])];
          if (col >= 0) full.middleCols(6 * col, 6) = J.middleCols(static_cast<Eigen::Index>(6 * i), 6);
        }
        H.noalias() += full.transpose() * full;
        b.noalias() += full.transpose() * r;
      }
      linearize = false;
    }
    S = H;
    S.diagonal() += lambda * H.diagonal();
    S.diagonal().array() += 1e-9;
    rhs = -b;
    size_t at = 0;
    for (size_t i = 0; i < X.size(); ++i) {
      const size_t n = points_[i].views.size(), begin = at;
      at += n;
      if (points_[i].constant) continue;
      Eigen::Matrix3d m = Hll[i];
      m.diagonal() += lambda * m.diagonal();
      m.diagonal().array() += 1e-9;
      inverse[i] = m.inverse();
      const Eigen::Vector3d y = inverse[i] * bl[i];
      for (size_t k = begin; k < at; ++k) {
        if (column[k] < 0) continue;
        rhs.segment<6>(6 * column[k]).noalias() += W[k] * y;
        const Eigen::Matrix<double, 6, 3> Y = W[k] * inverse[i];
        for (size_t l = begin; l < at; ++l) {
          if (column[l] < 0 || column[l] > column[k]) continue;
          S.block<6, 6>(6 * column[k], 6 * column[l]).noalias() -= Y * W[l].transpose();
        }
      }
    }
    const Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> llt(S);
    double relative = 0.0;
    bool better = llt.info() == Eigen::Success;
    if (better) {
      const Eigen::VectorXd d = llt.solve(rhs);
      next = pose;
      for (size_t i = 0; i < pose.size(); ++i) {
        if (column_[i] < 0) continue;
        const Eigen::Vector3d w = d.segment<3>(6 * column_[i]);
        Eigen::Matrix3d dR;
        ceres::AngleAxisToRotationMatrix(w.data(), dR.data());
        next[i].R = dR * pose[i].R;
        next[i].t += d.segment<3>(6 * column_[i] + 3);
      }
      X_next = X;
      at = 0;
      for (size_t i = 0; i < X.size(); ++i) {
        const size_t n = points_[i].views.size(), begin = at;
        at += n;
        if (points_[i].constant) continue;
        Eigen::Vector3d g = bl[i];
        for (size_t k = begin; k < at; ++k) {
          if (column[k] >= 0) g.noalias() += W[k].transpose() * d.segment<6>(6 * column[k]);
        }
        X_next[i].noalias() -= inverse[i] * g;
      }
      const double after = cost(next, X_next);
      better = after < c;
      if (better) {
        relative = (c - after) / std::max(c, 1e-12);
        pose.swap(next);
        X.swap(X_next);
        c = after;
      }
    }
    if (better) {
      lambda = std::max(lambda * 0.1, 1e-10);
      linearize = true;
      if (relative < 1e-6) break;
    } else {
      lambda = std::max(lambda, 1e-8) * 10.0;
      if (lambda > 1e6) break;
    }
  }
  for (size_t i = 0; i < pose.size(); ++i) {
    if (column_[i] < 0) continue;
    ceres::RotationMatrixToAngleAxis(pose[i].R.data(), poses_[i]->data());
    poses_[i]->tail<3>() = pose[i].t;
  }
  for (size_t i = 0; i < X.size(); ++i) {
    if (!points_[i].constant) *points_[i].position = X[i];
  }
  summary.final_cost = c;
  summary.iterations = iteration;
  return summary;
}

}  // namespace anchora
