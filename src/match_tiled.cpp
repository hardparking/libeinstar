#include "match_tiled.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace einstar::detail {

namespace {

// A pass is trusted only away from its edges, an eighth on each inner side,
// where a match is not just the edge of a search that missed the true
// disparity beyond it. Passes overlap by a quarter, so the trusted parts
// tile the window and each disparity has one trusted pass; an overlapping
// neighbour must not contradict it. On recorded frames a half overlap gave
// the same depth with ~30% more passes.
struct Tiling {
  int size, step, margin, passes;
  Tiling(int pass, int num_disp) : size(pass), step(3 * pass / 4), margin(pass / 8) {
    passes = num_disp <= size ? 1 : (num_disp - size + step - 1) / step + 1;
  }
  // Start of pass i relative to the window start; the last pass ends at the
  // window's end.
  int start(int i, int num_disp) const { return std::min(i * step, std::max(0, num_disp - size)); }
};

}  // namespace

cv::Mat match_tiled(WindowMatcher& m, const cv::Mat& l, const cv::Mat& r, int min_disp, int num_disp,
                    const DepthParams& p) {
  if (num_disp <= 0 || num_disp > kMaxTiledDisparities)
    throw std::invalid_argument("match_tiled: disparity window out of range");
  const Tiling t(m.pass_size(num_disp), num_disp);
  // Every pass searches [0, size) with the right image shifted by the
  // pass's start. Padding both images by `size` columns on the left keeps
  // every reachable right column inside the image.
  const int pad = t.size, width = pad + l.cols;
  cv::Mat lpad(l.rows, width, CV_8U, cv::Scalar(0));
  l.copyTo(lpad.colRange(pad, pad + l.cols));
  std::vector<cv::Mat> d(t.passes);
  for (int i = 0; i < t.passes; ++i) {
    // Right column c goes to pad + lo + c, so pass disparity d' means
    // disparity d' + lo.
    const int lo = min_disp + t.start(i, num_disp);
    cv::Mat rpad(r.rows, width, CV_8U, cv::Scalar(0));
    const int c0 = std::max(0, -(pad + lo)), c1 = std::min(r.cols, width - (pad + lo));
    if (c1 > c0) r.colRange(c0, c1).copyTo(rpad.colRange(pad + lo + c0, pad + lo + c1));
    const cv::Mat dp = m.match_pass(lpad, rpad, t.size, p);
    CV_Assert(dp.type() == CV_16S && dp.size() == lpad.size());
    d[i] = dp.colRange(pad, pad + l.cols);
  }

  // Merge in 1/16 pixel relative to min_disp, in int: absolute disparities
  // can exceed int16 (2047 pixels) on wide windows far from zero.
  cv::Mat merged(l.rows, l.cols, CV_16S, cv::Scalar(kNoMatch));
  const int end = 16 * num_disp;
  for (int v = 0; v < l.rows; ++v) {
    short* out = merged.ptr<short>(v);
    for (int u = 0; u < l.cols; ++u) {
      constexpr int none = -1;
      int best = none;
      bool ok = true;
      for (int i = 0; i < t.passes && ok; ++i) {
        const short x = d[i].ptr<short>(v)[u];
        if (x == kNoMatch) continue;
        const int lo = 16 * t.start(i, num_disp), hi = lo + 16 * t.size, xr = lo + x;
        const int core_lo = lo == 0 ? lo : lo + 16 * t.margin, core_hi = hi >= end ? hi : hi - 16 * t.margin;
        if (xr >= core_lo && xr < core_hi) {
          if (best != none && std::abs(best - xr) > 16) ok = false;
          best = xr;
        }
      }
      if (!ok || best == none || best >= end) continue;
      // Every pass whose window holds the match must agree or have none.
      for (int i = 0; i < t.passes && ok; ++i) {
        const short x = d[i].ptr<short>(v)[u];
        const int lo = 16 * t.start(i, num_disp);
        if (x != kNoMatch && best >= lo && best < lo + 16 * t.size && std::abs(best - (lo + x)) > 16) ok = false;
      }
      if (ok) out[u] = static_cast<short>(best);
    }
  }
  // SGBM's speckle filter, which the GPU matchers lack.
  if (p.speckle_window > 0) cv::filterSpeckles(merged, kNoMatch, p.speckle_window, 16 * p.speckle_range);

  cv::Mat out;
  merged.convertTo(out, CV_32F, 1.0 / 16.0, min_disp);
  out.setTo(-std::numeric_limits<float>::infinity(), merged == kNoMatch);
  return out;
}

#ifndef EINSTAR_WITH_CUDA
bool cuda_matching_available() { return false; }
std::shared_ptr<WindowMatcher> make_cuda_matcher() {
  throw std::runtime_error("libeinstar was built without CUDA (EINSTAR_WITH_CUDA)");
}
#endif

}  // namespace einstar::detail
