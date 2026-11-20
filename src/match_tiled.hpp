// Stereo matching with matchers whose disparity window is bounded
// (internal). The tiling and merge here are backend-independent; a backend
// supplies only one pass (WindowMatcher).
#pragma once

#include <opencv2/core.hpp>

#include <limits>
#include <memory>

#include "einstar/depth.hpp"

namespace einstar::detail {

// Pass output for pixels without a match.
constexpr short kNoMatch = std::numeric_limits<short>::min();

// One matching pass over a window [0, size) of disparities.
class WindowMatcher {
 public:
  virtual ~WindowMatcher() = default;
  // The window one pass searches when num_disp disparities are wanted: at
  // least num_disp if a single pass can search that many, else the widest
  // window it supports. A multiple of 8.
  virtual int pass_size(int num_disp) const = 0;
  // CV_16S disparity in 1/16 pixel for each pixel of `l`: column u matches
  // column u - d/16 of `r`, with 0 <= d < 16 * size; kNoMatch where there is
  // none. `l` and `r` are CV_8UC1 of the same size. Throws on device errors.
  virtual cv::Mat match_pass(const cv::Mat& l, const cv::Mat& r, int size, const DepthParams& p) = 0;
};

// Widest window match_tiled() takes: the merge keeps disparities relative to
// the window start in 1/16 pixel in int16 for OpenCV's speckle filter.
constexpr int kMaxTiledDisparities = std::numeric_limits<short>::max() / 16;

// The CPU matcher's contract with any WindowMatcher: CV_32F disparity
// u - ur of `l` against `r` (CV_8U, any widths, same height) in [min_disp,
// min_disp + num_disp); unmatched pixels are -inf. Windows wider than one
// pass are covered by overlapping passes and merged; then SGBM's speckle
// filter runs. num_disp <= kMaxTiledDisparities.
cv::Mat match_tiled(WindowMatcher& m, const cv::Mat& l, const cv::Mat& r, int min_disp, int num_disp,
                    const DepthParams& p);

// libSGM on CUDA (match_cuda.cpp). cuda_matching_available() is false
// without EINSTAR_WITH_CUDA or a CUDA device; make_cuda_matcher() then
// throws std::runtime_error.
bool cuda_matching_available();
std::shared_ptr<WindowMatcher> make_cuda_matcher();

}  // namespace einstar::detail
