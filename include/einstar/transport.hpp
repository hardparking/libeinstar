// USB transfer interface used by Device. The libusb implementation lives in
// device.cpp; tests drive Device through a simulated scanner instead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace einstar {

// Transfer status codes (values match libusb so its codes pass through).
inline constexpr int kTransferOk = 0;
inline constexpr int kTransferTimeout = -7;

class Transport {
 public:
  virtual ~Transport() = default;
  // Synchronous transfers on one endpoint (direction from the address bit).
  // Return kTransferOk, kTransferTimeout or another negative error, and set
  // `transferred` to the bytes moved.
  virtual int interrupt_transfer(std::uint8_t endpoint, std::uint8_t* data, std::size_t length,
                                 std::size_t& transferred, unsigned timeout_ms) = 0;
  virtual int bulk_transfer(std::uint8_t endpoint, std::uint8_t* data, std::size_t length,
                            std::size_t& transferred, unsigned timeout_ms) = 0;
  virtual void clear_halt(std::uint8_t endpoint) = 0;
  // Continuous reading of a bulk IN endpoint: between begin_stream and
  // end_stream, stream_transfer returns its transfers in order, like
  // bulk_transfer. A transport may keep reads queued so that the device never
  // waits for the host; by default each is a bulk_transfer of its own.
  virtual void begin_stream(std::uint8_t /*endpoint*/, std::size_t /*transfer_size*/) {}
  virtual int stream_transfer(std::uint8_t endpoint, std::uint8_t* data, std::size_t length,
                              std::size_t& transferred, unsigned timeout_ms) {
    return bulk_transfer(endpoint, data, length, transferred, timeout_ms);
  }
  virtual void end_stream(std::uint8_t /*endpoint*/) {}
  virtual std::string describe(int status) const = 0;
};

}  // namespace einstar
