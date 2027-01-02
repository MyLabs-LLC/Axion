#pragma once

#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

namespace axino {

struct BlimpItem {
    std::string uid;
    std::string field;
    std::string good;
    std::string bad;
};

struct ArcEasyItem {
    std::string id;
    std::string question;
    std::vector<std::string> choices;
    std::vector<std::string> labels;
    std::string answer;
};

namespace eval_json {

inline void skip_ws(std::string_view s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

inline std::string parse_string(std::string_view s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') {
        throw std::runtime_error("expected JSON string");
    }
    ++i;
    std::string out;
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return out;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= s.size()) throw std::runtime_error("unterminated JSON escape");
        const char e = s[i++];
        switch (e) {
            case '"':
            case '\\':
            case '/':
                out.push_back(e);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                if (i + 4 > s.size()) throw std::runtime_error("truncated JSON unicode escape");
                unsigned int cp = 0;
                for (int k = 0; k < 4; ++k) {
                    const char h = s[i++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                    else throw std::runtime_error("invalid JSON unicode escape");
                }
                if (cp <= 0x7Fu) {
                    out.push_back(static_cast<char>(cp));
                } else if (cp <= 0x7FFu) {
                    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                } else {
                    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
                break;
            }
            default:
                throw std::runtime_error("unsupported JSON escape");
        }
    }
    throw std::runtime_error("unterminated JSON string");
}

inline std::vector<std::string> parse_string_array(std::string_view s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') throw std::runtime_error("expected JSON array");
    ++i;
    std::vector<std::string> out;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') {
        ++i;
        return out;
    }
    while (i < s.size()) {
        out.push_back(parse_string(s, i));
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == ']') {
            ++i;
            return out;
        }
        throw std::runtime_error("expected ',' or ']' in JSON array");
    }
    throw std::runtime_error("unterminated JSON array");
}

inline void skip_value(std::string_view s, size_t& i);

inline void skip_object(std::string_view s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '{') throw std::runtime_error("expected JSON object");
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == '}') {
        ++i;
        return;
    }
    while (i < s.size()) {
        (void)parse_string(s, i);
        skip_ws(s, i);
        if (i >= s.size() || s[i] != ':') throw std::runtime_error("expected ':' in JSON object");
        ++i;
        skip_value(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == '}') {
            ++i;
            return;
        }
        throw std::runtime_error("expected ',' or '}' in JSON object");
    }
    throw std::runtime_error("unterminated JSON object");
}

inline void skip_value(std::string_view s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) throw std::runtime_error("expected JSON value");
    if (s[i] == '"') {
        (void)parse_string(s, i);
        return;
    }
    if (s[i] == '{') {
        skip_object(s, i);
        return;
    }
    if (s[i] == '[') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') {
            ++i;
            return;
        }
        while (i < s.size()) {
            skip_value(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') {
                ++i;
                continue;
            }
            if (i < s.size() && s[i] == ']') {
                ++i;
                return;
            }
            throw std::runtime_error("expected ',' or ']' in JSON array");
        }
        throw std::runtime_error("unterminated JSON array");
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
}

inline std::string object_string_field(std::string_view line, std::string_view key) {
    size_t i = 0;
    skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') throw std::runtime_error("expected JSON object line");
    ++i;
    while (i < line.size()) {
        skip_ws(line, i);
        if (i < line.size() && line[i] == '}') break;
        const std::string name = parse_string(line, i);
        skip_ws(line, i);
        if (i >= line.size() || line[i] != ':') throw std::runtime_error("expected ':' in JSON object");
        ++i;
        if (name == key) return parse_string(line, i);
        skip_value(line, i);
        skip_ws(line, i);
        if (i < line.size() && line[i] == ',') ++i;
    }
    throw std::runtime_error("missing JSON string field: " + std::string(key));
}

inline std::vector<std::string> object_string_array_field(std::string_view line, std::string_view key) {
    size_t i = 0;
    skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') throw std::runtime_error("expected JSON object line");
    ++i;
    while (i < line.size()) {
        skip_ws(line, i);
        if (i < line.size() && line[i] == '}') break;
        const std::string name = parse_string(line, i);
        skip_ws(line, i);
        if (i >= line.size() || line[i] != ':') throw std::runtime_error("expected ':' in JSON object");
        ++i;
        if (name == key) return parse_string_array(line, i);
        skip_value(line, i);
        skip_ws(line, i);
        if (i < line.size() && line[i] == ',') ++i;
    }
    throw std::runtime_error("missing JSON array field: " + std::string(key));
}

}  // namespace eval_json

inline std::vector<BlimpItem> load_blimp_jsonl(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("failed to open BLiMP JSONL: " + path.string());
    std::vector<BlimpItem> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        BlimpItem item;
        item.uid = eval_json::object_string_field(line, "uid");
        item.field = eval_json::object_string_field(line, "field");
        item.good = eval_json::object_string_field(line, "good");
        item.bad = eval_json::object_string_field(line, "bad");
        if (item.good.empty() || item.bad.empty()) {
            throw std::runtime_error("invalid BLiMP pair in " + path.string());
        }
        if (item.good == item.bad) {
            continue;
        }
        out.push_back(std::move(item));
    }
    if (out.empty()) throw std::runtime_error("empty BLiMP JSONL: " + path.string());
    return out;
}

inline std::vector<BlimpItem> subset_blimp_per_uid(const std::vector<BlimpItem>& items, int per_uid) {
    if (per_uid <= 0) return items;
    std::vector<BlimpItem> out;
    std::string current;
    int kept = 0;
    for (const auto& item : items) {
        if (item.uid != current) {
            current = item.uid;
            kept = 0;
        }
        if (kept < per_uid) {
            out.push_back(item);
            ++kept;
        }
    }
    return out;
}

inline std::vector<ArcEasyItem> load_arc_easy_jsonl(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("failed to open ARC-Easy JSONL: " + path.string());
    std::vector<ArcEasyItem> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        ArcEasyItem item;
        item.id = eval_json::object_string_field(line, "id");
        item.question = eval_json::object_string_field(line, "question");
        item.choices = eval_json::object_string_array_field(line, "choices");
        item.labels = eval_json::object_string_array_field(line, "labels");
        item.answer = eval_json::object_string_field(line, "answer");
        if (item.question.empty() || item.choices.size() < 2 || item.choices.size() != item.labels.size()) {
            throw std::runtime_error("invalid ARC-Easy item in " + path.string());
        }
        out.push_back(std::move(item));
    }
    if (out.empty()) throw std::runtime_error("empty ARC-Easy JSONL: " + path.string());
    return out;
}

}  // namespace axino
