#pragma once
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

// Model differences are data, shared by the host launcher and device runner.
struct ModelProfile {
    std::string id, meta_json, tokenizer_type, user_prefix, assistant_suffix, turn_end;
    std::vector<std::string> stop_strings;

    static ModelProfile Load(const std::string& path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("Cannot read model profile: " + path);
        const auto json = nlohmann::json::parse(file);
        ModelProfile profile{
            json.at("id").get<std::string>(), json.at("meta_json").get<std::string>(),
            json.at("tokenizer_type").get<std::string>(), json.at("user_prefix").get<std::string>(),
            json.at("assistant_suffix").get<std::string>(), json.at("turn_end").get<std::string>(),
            json.at("stop_strings").get<std::vector<std::string>>()};
        if (profile.id.empty() || profile.meta_json.empty() || profile.tokenizer_type.empty() ||
            profile.turn_end.empty() || profile.stop_strings.empty())
            throw std::runtime_error("Incomplete model profile");
        for (const auto& stop : profile.stop_strings)
            if (stop.empty()) throw std::runtime_error("Empty stop string in model profile");
        return profile;
    }

    std::string UserTurn(const std::string& text) const {
        return user_prefix + text + assistant_suffix;
    }

    std::string Followup(const std::string& prompt, const std::string& answer,
                         const std::string& question) const {
        std::string history = prompt + answer;
        if (history.size() < turn_end.size() ||
            history.compare(history.size() - turn_end.size(), turn_end.size(), turn_end) != 0)
            history += turn_end;
        return history + "\n" + UserTurn(question);
    }
};
