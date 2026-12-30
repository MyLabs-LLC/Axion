#pragma once

#include <array>
#include <string_view>

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

namespace axino {

struct CandleItem {
    std::string_view category;
    std::string_view prompt;
    std::string_view good;
    std::string_view bad;
};

// Fixed 32-item "Standard Candles" zero-shot minimal-pair suite.
// Never mutate mid-experiment so every scaling rung (1M -> 128M) and every
// layer-depth/data sweep is measured against the exact same ruler.
inline constexpr std::array<CandleItem, 32> kStandardCandles = {{
    // --- Science & World Knowledge (8) ---
    {"science", "The capital of France is", " Paris", " London"},
    {"science", "Water boils at 100 degrees", " Celsius", " meters"},
    {"science", "The Earth orbits around the", " Sun", " Moon"},
    {"science", "Photosynthesis converts sunlight into chemical", " energy", " metal"},
    {"science", "DNA molecules store genetic", " information", " gravity"},
    {"science", "Gravity pulls falling objects toward the", " ground", " ceiling"},
    {"science", "Humans must breathe air containing", " oxygen", " granite"},
    {"science", "The largest planet in our solar system is", " Jupiter", " Mercury"},

    // --- Reasoning & Common Sense (8) ---
    {"reasoning", "When solid ice melts, it turns into liquid", " water", " stone"},
    {"reasoning", "Because it started raining heavily, she opened her", " umbrella", " oven"},
    {"reasoning", "The sun rises in the east and sets in the", " west", " north"},
    {"reasoning", "A triangle has three sides, while a square has", " four", " nine"},
    {"reasoning", "Heavy iron sinks in water, whereas dry wood", " floats", " melts"},
    {"reasoning", "To see clearly in a dark room, turn on the", " light", " clock"},
    {"reasoning", "Before crossing a busy street, look both", " ways", " clouds"},
    {"reasoning", "Winter nights are cold, whereas summer afternoons are", " warm", " empty"},

    // --- Grammar & Coherence (8) ---
    {"grammar", "The dogs in the park", " are running", " is running"},
    {"grammar", "She walked to the quiet library to", " read", " reads"},
    {"grammar", "The scientist carefully analyzed the experimental", " data", " purple"},
    {"grammar", "Every morning he drinks a hot cup of", " coffee", " bicycle"},
    {"grammar", "The students finished writing their history", " essays", " oceans"},
    {"grammar", "An apple a day keeps the", " doctor", " window"},
    {"grammar", "Birds use their wings to fly through the", " sky", " carpet"},
    {"grammar", "After a long day of work, he felt very", " tired", " triangle"},

    // --- Math & Code (8) ---
    {"math_code", "Two plus two equals", " four", " nine"},
    {"math_code", "Ten minus three equals", " seven", " two"},
    {"math_code", "Half of one hundred is", " fifty", " eleven"},
    {"math_code", "A binary bit can only be zero or", " one", " six"},
    {"math_code", "In Python, a function is defined with the keyword", " def", " var"},
    {"math_code", "In C++, a whole number variable uses the type", " int", " def"},
    {"math_code", "In computer memory, one byte contains eight", " bits", " miles"},
    {"math_code", "A loop that never terminates is called an infinite", " loop", " chair"},
}};

}  // namespace axino
