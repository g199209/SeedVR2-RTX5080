#pragma once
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
    void read(const std::function<void(const AVFrame&)>&);
    AVFormatContext* format{};
    AVCodecContext* decoder{};
    AVBufferRef* device{};
    int video = -1, audio = -1;
    std::vector<Packet> audio_packets;
    std::vector<Timing> timing;
};
class VideoOutput {
  public:
    VideoOutput(const std::filesystem::path&, VideoInput&);
    ~VideoOutput();
    Frame frame();
    void write(AVFrame*);
    void finish();

  private:
    void drain();
    VideoInput& input;
    AVFormatContext* format{};
    AVCodecContext* encoder{};
    AVStream *video{}, *audio{};
    size_t next_audio = 0;
    void audio_until(int64_t, bool);
};
