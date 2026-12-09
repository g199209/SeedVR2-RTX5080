#include "video.hpp"
#include <stdexcept>
extern "C" {
#include <libavutil/opt.h>
}
static void avcheck(int code, const char* operation) {
    if (code < 0) {
        char msg[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(code, msg, sizeof msg);
        throw std::runtime_error(std::string(operation) + ": " + msg);
    }
}
static Frame frame_alloc() {
    Frame p(av_frame_alloc());
    if (!p)
        throw std::bad_alloc();
    return p;
}
static Packet packet_alloc() {
    Packet p(av_packet_alloc());
    if (!p)
        throw std::bad_alloc();
    return p;
}
VideoInput::VideoInput(const std::filesystem::path& path) {
    try {
        avcheck(avformat_open_input(&format, path == "-" ? "pipe:0" : path.c_str(), nullptr, nullptr),
                "open input");
        avcheck(avformat_find_stream_info(format, nullptr), "stream info");
        video = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        avcheck(video, "video stream");
        audio = av_find_best_stream(format, AVMEDIA_TYPE_AUDIO, -1, video, nullptr, 0);
        auto* stream = format->streams[video];
        auto* p = stream->codecpar;
        if (p->codec_id != AV_CODEC_ID_H264 || p->width <= 0 || p->height <= 0 ||
            (p->format != AV_PIX_FMT_NONE && p->format != AV_PIX_FMT_YUV420P))
            throw std::runtime_error("input must be H.264 yuv420p with known dimensions");
        size = {p->width, p->height};
        if (audio >= 0 && format->streams[audio]->codecpar->codec_id != AV_CODEC_ID_AAC)
            throw std::runtime_error("expected AAC audio");
        for (unsigned i = 0; i < format->nb_streams; ++i)
            if (int(i) != video && int(i) != audio)
                format->streams[i]->discard = AVDISCARD_ALL;
        AVDictionary* options = nullptr;
        av_dict_set(&options, "primary_ctx", "1", 0);
        int rc = av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_CUDA, nullptr, options, 0);
        av_dict_free(&options);
        avcheck(rc, "CUDA primary context");
        auto* codec = avcodec_find_decoder_by_name("h264_cuvid");
        if (!codec)
            throw std::runtime_error("missing h264_cuvid");
        decoder = avcodec_alloc_context3(codec);
        if (!decoder)
            throw std::bad_alloc();
        avcheck(avcodec_parameters_to_context(decoder, p), "decoder parameters");
        decoder->pkt_timebase = stream->time_base;
        decoder->hw_device_ctx = av_buffer_ref(device);
        decoder->get_format = [](AVCodecContext*, const AVPixelFormat* formats) {
            for (; *formats != AV_PIX_FMT_NONE; ++formats)
                if (*formats == AV_PIX_FMT_CUDA)
                    return *formats;
            return AV_PIX_FMT_NONE;
        };
        avcheck(avcodec_open2(decoder, codec, nullptr), "open NVDEC");
    } catch (...) {
        avcodec_free_context(&decoder);
        av_buffer_unref(&device);
        avformat_close_input(&format);
        throw;
    }
}
VideoInput::~VideoInput() {
    avcodec_free_context(&decoder);
    av_buffer_unref(&device);
    avformat_close_input(&format);
}
void VideoInput::read(const std::function<void(const AVFrame&)>& consume,
                      const std::function<void(AVPacket&)>& audio_packet) {
    auto pkt = packet_alloc();
    auto f = frame_alloc();
    int64_t previous = AV_NOPTS_VALUE;
    auto receive = [&] {
        int rc;
        while ((rc = avcodec_receive_frame(decoder, f.get())) >= 0) {
            if (f->format != AV_PIX_FMT_CUDA || !f->hw_frames_ctx || f->width != size.width ||
                f->height != size.height)
                throw std::runtime_error("unexpected NVDEC frame");
            const auto* surfaces = reinterpret_cast<const AVHWFramesContext*>(f->hw_frames_ctx->data);
            if (surfaces->sw_format != AV_PIX_FMT_NV12)
                throw std::runtime_error("expected an 8-bit 4:2:0 NVDEC surface");
            int64_t pts = f->best_effort_timestamp;
            if (pts == AV_NOPTS_VALUE || (previous != AV_NOPTS_VALUE && pts <= previous))
                throw std::runtime_error("non-monotonic video timestamps");
            previous = pts;
            consume(*f);
            av_frame_unref(f.get());
        }
        if (rc != AVERROR(EAGAIN) && rc != AVERROR_EOF)
            avcheck(rc, "receive decoded frame");
    };
    int rc;
    while ((rc = av_read_frame(format, pkt.get())) >= 0) {
        if (pkt->stream_index == video) {
            avcheck(avcodec_send_packet(decoder, pkt.get()), "submit video packet");
            receive();
        } else if (pkt->stream_index == audio && audio_packet) {
            audio_packet(*pkt);
        }
        av_packet_unref(pkt.get());
    }
    if (rc != AVERROR_EOF)
        avcheck(rc, "read packet");
    avcheck(avcodec_send_packet(decoder, nullptr), "flush NVDEC");
    receive();
    if (previous == AV_NOPTS_VALUE)
        throw std::runtime_error("video has no frames");
}
VideoOutput::VideoOutput(const std::filesystem::path& path, VideoInput& in, ImageSize output)
    : input(in) {
    try {
        avcheck(avformat_alloc_output_context2(&format, nullptr, "mp4", path.c_str()),
                "create video muxer");
        auto* codec = avcodec_find_encoder_by_name("h264_nvenc");
        if (!codec)
            throw std::runtime_error("missing h264_nvenc");
        encoder = avcodec_alloc_context3(codec);
        if (!encoder)
            throw std::bad_alloc();
        auto* src = in.format->streams[in.video];
        encoder->time_base = src->time_base;
        encoder->framerate = av_guess_frame_rate(in.format, src, nullptr);
        encoder->width = output.width;
        encoder->height = output.height;
        encoder->pix_fmt = AV_PIX_FMT_CUDA;
        encoder->max_b_frames = 0;
        encoder->sample_aspect_ratio = src->sample_aspect_ratio;
        encoder->colorspace = AVCOL_SPC_BT709;
        encoder->color_range = AVCOL_RANGE_MPEG;
        encoder->color_primaries = AVCOL_PRI_BT709;
        encoder->color_trc = AVCOL_TRC_IEC61966_2_1;
        encoder->flags |= AV_CODEC_FLAG_FRAME_DURATION;
        if (format->oformat->flags & AVFMT_GLOBALHEADER)
            encoder->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        encoder->hw_frames_ctx = av_hwframe_ctx_alloc(in.device);
        if (!encoder->hw_frames_ctx)
            throw std::bad_alloc();
        auto* frames = reinterpret_cast<AVHWFramesContext*>(encoder->hw_frames_ctx->data);
        frames->format = AV_PIX_FMT_CUDA;
        frames->sw_format = AV_PIX_FMT_NV12;
        frames->width = output.width;
        frames->height = output.height;
        avcheck(av_hwframe_ctx_init(encoder->hw_frames_ctx), "CUDA output surfaces");
        AVDictionary* options = nullptr;
        av_dict_set(&options, "preset", "p5", 0);
        av_dict_set(&options, "rc", "constqp", 0);
        av_dict_set(&options, "qp", "16", 0);
        int rc = avcodec_open2(encoder, codec, &options);
        av_dict_free(&options);
        avcheck(rc, "open NVENC");
        video = avformat_new_stream(format, nullptr);
        if (!video)
            throw std::bad_alloc();
        video->time_base = encoder->time_base;
        video->avg_frame_rate = encoder->framerate;
        avcheck(avcodec_parameters_from_context(video->codecpar, encoder), "output video parameters");
        if (in.audio >= 0) {
            audio = avformat_new_stream(format, nullptr);
            if (!audio)
                throw std::bad_alloc();
            auto* a = in.format->streams[in.audio];
            avcheck(avcodec_parameters_copy(audio->codecpar, a->codecpar), "copy AAC parameters");
            audio->time_base = a->time_base;
            audio->codecpar->codec_tag = 0;
        }
        avcheck(avio_open(&format->pb, path.c_str(), AVIO_FLAG_WRITE), "open output");
        avcheck(avformat_write_header(format, nullptr), "container header");
    } catch (...) {
        avcodec_free_context(&encoder);
        if (format) {
            avio_closep(&format->pb);
            avformat_free_context(format);
        }
        throw;
    }
}
VideoOutput::~VideoOutput() {
    avcodec_free_context(&encoder);
    if (format) {
        avio_closep(&format->pb);
        avformat_free_context(format);
    }
}
Frame VideoOutput::frame() {
    auto f = frame_alloc();
    avcheck(av_hwframe_get_buffer(encoder->hw_frames_ctx, f.get(), 0), "allocate NVENC surface");
    return f;
}
void VideoOutput::write_audio(AVPacket& pkt) {
    av_packet_rescale_ts(&pkt, input.format->streams[input.audio]->time_base, audio->time_base);
    pkt.stream_index = audio->index;
    avcheck(av_interleaved_write_frame(format, &pkt), "mux AAC");
}
void VideoOutput::drain() {
    auto pkt = packet_alloc();
    const auto* source = input.format->streams[input.video];
    int rc;
    while ((rc = avcodec_receive_packet(encoder, pkt.get())) >= 0) {
        // MP4 edit lists can end partway through the last coded frame. The
        // encoder uses the source time base, so preserve that presentation end.
        if (source->start_time != AV_NOPTS_VALUE && source->duration > 0 &&
            pkt->pts >= source->start_time) {
            auto remaining = source->duration - (pkt->pts - source->start_time);
            auto duration = pkt->duration;
            if (duration <= 0 && encoder->framerate.num > 0)
                duration = av_rescale_q(1, av_inv_q(encoder->framerate), encoder->time_base);
            if (remaining > 0 && remaining < duration)
                pkt->duration = remaining;
        }
        av_packet_rescale_ts(pkt.get(), encoder->time_base, video->time_base);
        pkt->stream_index = video->index;
        avcheck(av_interleaved_write_frame(format, pkt.get()), "mux H.264");
    }
    if (rc != AVERROR(EAGAIN) && rc != AVERROR_EOF)
        avcheck(rc, "receive NVENC packet");
}
void VideoOutput::write(AVFrame* f) {
    avcheck(avcodec_send_frame(encoder, f), "submit NVENC surface");
    drain();
}
void VideoOutput::finish() {
    write(nullptr);
    avcheck(av_write_trailer(format), "container trailer");
    avcheck(avio_closep(&format->pb), "close MP4");
}
