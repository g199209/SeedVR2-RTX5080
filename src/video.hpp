#pragma once
#include "geometry.hpp"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
}
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>
struct FrameFree {
    void operator()(AVFrame* p) const {
        av_frame_free(&p);
    }
};
struct PacketFree {
    void operator()(AVPacket* p) const {
        av_packet_free(&p);
    }
};
using Frame = std::unique_ptr<AVFrame, FrameFree>;
using Packet = std::unique_ptr<AVPacket, PacketFree>;
struct Timing {
    int64_t pts, duration;
};
class VideoInput {
  public:
    explicit VideoInput(const std::filesystem::path&);
    ~VideoInput();
    void read(const std::function<void(const AVFrame&)>&,
              const std::function<void(AVPacket&)>& audio_packet = {});
    ImageSize size{};
    AVFormatContext* format{};
    AVCodecContext* decoder{};
    AVBufferRef* device{};
    int video = -1, audio = -1;
};
class VideoOutput {
  public:
    VideoOutput(const std::filesystem::path&, VideoInput&, ImageSize output);
    ~VideoOutput();
    Frame frame();
    void write(AVFrame*);
    void finish();
    void write_audio(AVPacket&);

  private:
    void drain();
    VideoInput& input;
    AVFormatContext* format{};
    AVCodecContext* encoder{};
    AVStream *video{}, *audio{};
};
