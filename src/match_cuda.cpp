// MatchBackend::Cuda: one pass of libSGM (https://github.com/fixstars/libSGM)
// for match_tiled(). Built with EINSTAR_WITH_CUDA.
#include "match_tiled.hpp"

#include <cuda_runtime.h>
#include <libsgm.h>

#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace einstar::detail {

namespace {

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

class CudaMatcher final : public WindowMatcher {
 public:
  // libSGM searches 64, 128 or 256 disparities.
  int pass_size(int num_disp) const override {
    for (int s : {64, 128}) if (num_disp <= s) return s;
    return 256;
  }

  cv::Mat match_pass(const cv::Mat& l, const cv::Mat& r, int size, const DepthParams& p) override {
    std::lock_guard<std::mutex> lock(m_);
    // libSGM's kernels want a width that is a multiple of 32.
    const int width = (l.cols + 31) / 32 * 32;
    cv::Mat lw = l, rw = r;
    if (width != l.cols) {
      cv::copyMakeBorder(l, lw, 0, 0, 0, width - l.cols, cv::BORDER_CONSTANT, cv::Scalar(0));
      cv::copyMakeBorder(r, rw, 0, 0, 0, width - r.cols, cv::BORDER_CONSTANT, cv::Scalar(0));
    }
    const Key key{width, l.rows, size, p.cuda_p1, p.cuda_p2, p.uniqueness_ratio};
    // libSGM's CUDA_CHECK only prints, so a failed allocation (the cost
    // volume is ~1 GB at the defaults) or kernel launch would leave the
    // output unwritten. Clear any earlier error, then check after each step.
    cudaGetLastError();
    auto& s = sgm_[key];
    if (!s) {
      // SGBM keeps a match when best * (100 + u) / 100 < second best;
      // libSGM when best <= uniqueness * second best.
      const sgm::StereoSGM::Parameters param(p.cuda_p1, p.cuda_p2, 100.f / (100.f + p.uniqueness_ratio), true,
                                             sgm::PathType::SCAN_8PATH, 0, 1);
      s = std::make_unique<sgm::StereoSGM>(width, l.rows, size, 8, 16, sgm::EXECUTE_INOUT_HOST2HOST, param);
    }
    const short invalid = static_cast<short>(s->get_invalid_disparity());
    cv::Mat d16(l.rows, width, CV_16S, cv::Scalar(invalid));
    s->execute(lw.data, rw.data, d16.data);
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaGetLastError();
    check_failed(e, key);
    d16 = d16.colRange(0, l.cols).clone();
    d16.setTo(kNoMatch, d16 < 0);  // libSGM's invalid value, and anything below the window
    return d16;
  }

 private:
  using Key = std::tuple<int, int, int, int, int, int>;

  // Drops the instance so the next pass allocates afresh, then throws.
  void check_failed(cudaError_t e, const Key& key) {
    if (e == cudaSuccess) return;
    sgm_.erase(key);
    check_cuda(e, "stereo matching");
  }

  std::mutex m_;
  // libSGM allocates its device buffers per image size, window and
  // parameters; keep them.
  std::map<Key, std::unique_ptr<sgm::StereoSGM>> sgm_;
};

}  // namespace

bool cuda_matching_available() {
  static const bool available = [] {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
  }();
  return available;
}

std::shared_ptr<WindowMatcher> make_cuda_matcher() {
  if (!cuda_matching_available()) throw std::runtime_error("no CUDA device");
  return std::make_shared<CudaMatcher>();
}

}  // namespace einstar::detail
