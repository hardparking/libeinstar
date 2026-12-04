// match_tiled() with a stand-in for a bounded-window GPU matcher: OpenCV's
// SGBM limited to passes of at most 256 disparities, like libSGM. Rows hold
// bands of known disparity spread over a window several passes wide, so
// every band is found by one or two passes and the merge must keep the
// right one. The merge drops a pixel when a pass that cannot hold the true
// disparity reports a confident match elsewhere, so coverage falls short
// of a single SGBM pass (~100% here), but nothing it keeps may be wrong.
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "match_tiled.hpp"

using namespace einstar;

namespace {

class SgbmWindow final : public detail::WindowMatcher {
 public:
  explicit SgbmWindow(int max_size) : max_(max_size) {}
  int pass_size(int num_disp) const override { return std::min(max_, (num_disp + 15) / 16 * 16); }
  cv::Mat match_pass(const cv::Mat& l, const cv::Mat& r, int size, const DepthParams& p) override {
    ++passes;
    const int b = p.block_size;
    auto sgbm = cv::StereoSGBM::create(0, size, b, p.p1_factor * b * b, p.p2_factor * b * b, 1, 0,
                                       p.uniqueness_ratio, 0, 0, cv::StereoSGBM::MODE_SGBM_3WAY);
    cv::Mat d16;
    sgbm->compute(l, r, d16);
    d16.setTo(detail::kNoMatch, d16 < 0);
    return d16;
  }
  int passes = 0;

 private:
  int max_;
};

// Left image = texture; right row v is the texture shifted so that left
// column u matches right column u - disp[v / band].
void make_pair(const std::vector<int>& disp, int band, int cols, cv::Mat& l, cv::Mat& r) {
  const int rows = band * static_cast<int>(disp.size());
  cv::Mat tex(rows, cols, CV_8U);
  cv::RNG rng(7);
  rng.fill(tex, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(tex, tex, {3, 3}, 0.8);
  l = tex;
  r = cv::Mat(rows, cols, CV_8U, cv::Scalar(0));
  for (int v = 0; v < rows; ++v) {
    const int d = disp[v / band];
    if (d < cols) tex.row(v).colRange(d, cols).copyTo(r.row(v).colRange(0, cols - d));
  }
}

int check(const char* name, const std::vector<int>& disp, int min_disp, int num_disp, int cols, int min_passes) {
  constexpr int band = 32;
  cv::Mat l, r;
  make_pair(disp, band, cols, l, r);
  SgbmWindow m(256);
  DepthParams p;
  const cv::Mat d = detail::match_tiled(m, l, r, min_disp, num_disp, p);
  int failures = 0;
  if (m.passes < min_passes) {
    std::printf("FAIL %s: %d passes, expected at least %d\n", name, m.passes, min_passes);
    ++failures;
  }
  for (std::size_t i = 0; i < disp.size(); ++i) {
    // Away from band edges, where SGBM smooths across the step.
    long found = 0, wrong = 0, total = 0;
    for (int v = static_cast<int>(i) * band + 6; v < static_cast<int>(i + 1) * band - 6; ++v)
      for (int u = disp[i] + 8; u < cols - 8; ++u) {
        ++total;
        const float x = d.at<float>(v, u);
        if (std::isinf(x)) continue;
        if (std::abs(x - disp[i]) <= 1.f) ++found;
        else ++wrong;
      }
    const double cov = total ? double(found) / total : 0, err = total ? double(wrong) / total : 0;
    std::printf("%s: disparity %d, %.1f%% found, %.2f%% wrong\n", name, disp[i], cov * 100, err * 100);
    if (cov < 0.8 || err > 0.001) {
      std::printf("FAIL %s band %d\n", name, disp[i]);
      ++failures;
    }
  }
  return failures;
}

}  // namespace

int main() {
  int failures = 0;
  // Window [32, 736): four passes of 256 starting every 192, so bands sit
  // in trusted cores, in overlaps and in the first and last pass.
  failures += check("wide window", {40, 127, 150, 223, 260, 380, 500, 610, 700, 730}, 32, 704, 1100, 4);
  // Past 2047 pixels a disparity in 1/16 pixel no longer fits in int16.
  failures += check("far window", {2010, 2050, 2150, 2290}, 2000, 304, 2600, 2);
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
