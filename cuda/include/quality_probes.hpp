#pragma once

#include <array>
#include <string_view>

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

namespace axino {

struct QualityProbe {
    std::string_view category;
    std::string_view prompt;
    std::string_view good;
    std::string_view bad;
};

// Fixed harder zero-shot minimal-pair exam. Do not mutate mid-ladder.
// Distractors are closer than the original Standard Candles so small models
// cannot pass on unigram frequency alone.
inline constexpr std::array<QualityProbe, 64> kQualityProbes = {{
    // Science (16)
    {"science", "The capital of France is", " Paris", " Lyon"},
    {"science", "The capital of Japan is", " Tokyo", " Kyoto"},
    {"science", "Water freezes at zero degrees", " Celsius", " meters"},
    {"science", "The Earth orbits the Sun once every", " year", " hour"},
    {"science", "Photosynthesis happens mainly in plant", " leaves", " roots"},
    {"science", "DNA is stored in the cell", " nucleus", " membrane"},
    {"science", "The chemical symbol for gold is", " Au", " Ag"},
    {"science", "Sound travels faster through", " water", " vacuum"},
    {"science", "The largest ocean on Earth is the", " Pacific", " Arctic"},
    {"science", "Humans have how many pairs of chromosomes", " twenty three", " twelve"},
    {"science", "A light-year measures", " distance", " time"},
    {"science", "The boiling point of water falls when air pressure", " drops", " doubles"},
    {"science", "Insulin is produced by the", " pancreas", " kidney"},
    {"science", "Electrons have a", " negative", " positive"},
    {"science", "The speed of light is fastest in", " vacuum", " glass"},
    {"science", "Mars is known as the", " red planet", " blue planet"},

    // Reasoning (16)
    {"reasoning", "If all mammals are warm-blooded and whales are mammals, then whales are", " warm-blooded", " cold-blooded"},
    {"reasoning", "Ice is less dense than liquid water, so ice", " floats", " sinks"},
    {"reasoning", "A farmer has 3 cows and buys 2 more. The farmer now has", " five", " six"},
    {"reasoning", "If it is raining, the streets are wet. The streets are dry, so it is", " not raining", " raining"},
    {"reasoning", "The day after Monday is", " Tuesday", " Sunday"},
    {"reasoning", "A square has four equal sides and four", " right angles", " curved edges"},
    {"reasoning", "If you mix blue and yellow paint you get", " green", " purple"},
    {"reasoning", "North is opposite", " south", " east"},
    {"reasoning", "A leap year has", " 366 days", " 364 days"},
    {"reasoning", "If a train leaves at 3 and the ride takes 2 hours, it arrives at", " 5", " 6"},
    {"reasoning", "Glass is transparent, so you can", " see through it", " eat it"},
    {"reasoning", "The more you practice a skill, the more", " skilled you become", " the skill disappears"},
    {"reasoning", "A shadow is longest when the sun is", " low", " overhead"},
    {"reasoning", "If every bird has feathers and a robin is a bird, a robin has", " feathers", " fur"},
    {"reasoning", "Hot air rises because it is", " less dense", " heavier"},
    {"reasoning", "You cannot see stars well in a city because of", " light pollution", " ocean tides"},

    // Grammar (16)
    {"grammar", "Neither of the answers", " is correct", " are correct"},
    {"grammar", "The committee", " has reached", " have reaching"},
    {"grammar", "She has lived here", " for ten years", " since ten years"},
    {"grammar", "If I were you, I", " would wait", " will waited"},
    {"grammar", "The book that I borrowed", " was interesting", " were interesting"},
    {"grammar", "He suggested that she", " leave early", " leaves early"},
    {"grammar", "There", " are many reasons", " is many reasons"},
    {"grammar", "I look forward to", " meeting you", " meet you"},
    {"grammar", "The data", " are consistent", " is consist"},
    {"grammar", "She speaks English", " fluently", " fluent"},
    {"grammar", "This is the best film I", " have ever seen", " have ever saw"},
    {"grammar", "Hardly", " had he arrived", " he had arrive"},
    {"grammar", "The children", " themselves finished", " theirselves finished"},
    {"grammar", "Not only did she win, she", " also broke the record", " also breaking the record"},
    {"grammar", "Each of the players", " has a locker", " have a locker"},
    {"grammar", "I would rather", " stay home", " staying home"},

    // Math and code (16)
    {"math_code", "Seven times eight equals", " fifty six", " forty eight"},
    {"math_code", "The square root of 81 is", " nine", " eight"},
    {"math_code", "Fifteen percent of 200 is", " thirty", " twenty"},
    {"math_code", "A prime number greater than two is always", " odd", " even"},
    {"math_code", "The derivative of x squared is", " two x", " x"},
    {"math_code", "In Python, a list is written with", " square brackets", " angle brackets"},
    {"math_code", "In C, the entry point of a program is", " main", " start"},
    {"math_code", "A stack is a", " last in first out", " first in first out"},
    {"math_code", "Binary 1010 equals decimal", " ten", " twelve"},
    {"math_code", "The time complexity of binary search is", " logarithmic", " quadratic"},
    {"math_code", "HTTP status 404 means", " not found", " server error"},
    {"math_code", "In SQL, rows are filtered with", " WHERE", " GROUP"},
    {"math_code", "A mutex is used to protect", " shared state", " screen brightness"},
    {"math_code", "The hexadecimal digit after 9 is", " A", " G"},
    {"math_code", "Two to the power of ten equals", " 1024", " 1000"},
    {"math_code", "An algorithm that never terminates is", " nonterminating", " constant time"},
}};

inline constexpr std::array<std::string_view, 8> kGenerationPrompts = {{
    "The history of science begins with",
    "In a small village near the river,",
    "The student opened the textbook and",
    "A reliable experiment must always",
    "Once the storm passed, the town",
    "To solve the equation, first",
    "The engineer inspected the bridge because",
    "In the library, she found a letter that",
}};

}  // namespace axino
