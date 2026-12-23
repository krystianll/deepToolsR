#pragma once

// Line-by-line reading of plain and gzip text files in large chunks, shared by
// the region loader (BED/GTF) and the bedGraph reader of region_signal.

#include <zlib.h>

#include <cerrno>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "display_path.hpp"

namespace dtp {

constexpr std::size_t LINE_CHUNK = 1 << 20;

// Lines of a stream without the newline ('\r\n' counts as one newline, as in
// Python's text mode); the final line need not end with a newline.
class LineReader {
public:
    using Reader = std::function<std::size_t(char *, std::size_t)>;

    explicit LineReader(Reader read) : read_(std::move(read)), buffer_(LINE_CHUNK) {}

    bool next(std::string_view &line) {
        for (;;) {
            const char *newline = static_cast<const char *>(
                std::memchr(buffer_.data() + pos_, '\n', end_ - pos_));
            if (newline) {
                std::size_t at = newline - buffer_.data();
                line = trim_cr(std::string_view(buffer_.data() + pos_, at - pos_));
                pos_ = at + 1;
                return true;
            }
            if (eof_) {
                if (pos_ == end_) return false;
                line = trim_cr(std::string_view(buffer_.data() + pos_, end_ - pos_));
                pos_ = end_;
                return true;
            }
            fill();
        }
    }

private:
    static std::string_view trim_cr(std::string_view s) {
        if (!s.empty() && s.back() == '\r') s.remove_suffix(1);
        return s;
    }
    void fill() {
        std::memmove(buffer_.data(), buffer_.data() + pos_, end_ - pos_);
        end_ -= pos_;
        pos_ = 0;
        if (buffer_.size() - end_ < LINE_CHUNK / 2) buffer_.resize(buffer_.size() * 2);
        std::size_t got = read_(buffer_.data() + end_, buffer_.size() - end_);
        end_ += got;
        eof_ = got == 0;
    }
    Reader read_;
    std::vector<char> buffer_;
    std::size_t pos_ = 0, end_ = 0;
    bool eof_ = false;
};

// Feed `parse` the lines of a plain or gzip file.
template <class Parse>
void read_gzip(const std::string &path, Parse parse) {
    gzFile file = gzopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + display_path(path) + ": " + std::strerror(errno));
    std::unique_ptr<gzFile_s, int (*)(gzFile)> guard(file, gzclose);
    gzbuffer(file, LINE_CHUNK);
    parse(LineReader([&](char *dest, std::size_t size) {
        int got = gzread(file, dest, static_cast<unsigned>(std::min<std::size_t>(size, 1u << 30)));
        // zlib >= 1.3.2 reports a truncated stream only alongside the read that
        // hit it (possibly with data) and clears it on the next gzread: check every read.
        int code = Z_OK;
        const char *message = gzerror(file, &code);
        if (got < 0 || code != Z_OK) {
            // zlib prefixes its message with the path it was given
            std::string_view text = message;
            const std::string prefix = path + ": ";
            if (text.substr(0, prefix.size()) == prefix) text.remove_prefix(prefix.size());
            throw std::runtime_error(display_path(path) + ": " +
                                     (code == Z_BUF_ERROR ? "truncated gzip file" : std::string(text)));
        }
        return static_cast<std::size_t>(got);
    }));
}

}  // namespace dtp
