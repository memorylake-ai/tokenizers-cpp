#include <tokenizers_c.h>
#include <tokenizers_cpp.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using tokenizers::EncodeFlags;
using tokenizers::EncodeOptions;
using tokenizers::Tokenizer;
using tokenizers::TokenizerError;
using tokenizers::TokenizerErrorCode;

constexpr const char* kTokenizerJson = R"json(
{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {
      "id": 11,
      "content": "<special>",
      "single_word": false,
      "lstrip": false,
      "rstrip": false,
      "normalized": false,
      "special": true
    },
    {
      "id": 12,
      "content": "<added>",
      "single_word": false,
      "lstrip": false,
      "rstrip": false,
      "normalized": true,
      "special": false
    }
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "ByteLevel",
    "add_prefix_space": false,
    "trim_offsets": true,
    "use_regex": false
  },
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"SpecialToken": {"id": "<special>", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}}
    ],
    "pair": [
      {"Sequence": {"id": "A", "type_id": 0}},
      {"Sequence": {"id": "B", "type_id": 1}}
    ],
    "special_tokens": {
      "<special>": {
        "id": "<special>",
        "ids": [11],
        "tokens": ["<special>"]
      }
    }
  },
  "decoder": {
    "type": "ByteLevel",
    "add_prefix_space": true,
    "trim_offsets": true,
    "use_regex": true
  },
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "[UNK]",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {
      "[UNK]": 0,
      "<": 1,
      ">": 2,
      "s": 3,
      "p": 4,
      "e": 5,
      "c": 6,
      "i": 7,
      "a": 8,
      "l": 9,
      "d": 10
    },
    "merges": []
  }
}
)json";

const std::vector<int32_t> kOrdinarySpecial = {1, 3, 4, 5, 6, 7, 8, 9, 2};
const std::vector<int32_t> kOrdinaryAdded = {1, 8, 10, 10, 5, 10, 2};

template <typename T>
void ExpectEqual(const T& actual, const T& expected, const std::string& context) {
  if (actual != expected) {
    throw std::runtime_error("Unexpected result: " + context);
  }
}

template <typename Function>
void ExpectTokenizerError(Function&& function, TokenizerErrorCode expected_code,
                          const std::string& context) {
  try {
    function();
  } catch (const TokenizerError& error) {
    if (error.code() != expected_code) {
      throw std::runtime_error("Unexpected tokenizer error category: " + context);
    }
    if (std::string(error.what()).empty()) {
      throw std::runtime_error("Tokenizer error message is empty: " + context);
    }
    return;
  }
  throw std::runtime_error("Expected tokenizer error was not raised: " + context);
}

EncodeOptions Options(EncodeFlags flags, bool add_special_tokens = false) {
  return EncodeOptions{add_special_tokens, flags};
}

std::vector<int32_t> Concatenate(const std::vector<int32_t>& lhs, const std::vector<int32_t>& rhs) {
  std::vector<int32_t> result = lhs;
  result.insert(result.end(), rhs.begin(), rhs.end());
  return result;
}

// RWKV's factory currently consumes a model path. This fixture owns a minimal msgpack vocabulary
// for the duration of the unsupported-policy checks and removes it on every exit path.
class RwkvModelFile {
 public:
  RwkvModelFile() {
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const uint32_t nonce = std::random_device{}();
    path_ = std::filesystem::temp_directory_path() /
            ("tokenizers_cpp_rwkv_" + std::to_string(timestamp) + "_" + std::to_string(nonce));

    // msgpack map {0: "a", 1: "b"} is enough for deterministic default encoding of "ab".
    constexpr unsigned char kModel[] = {0x82, 0x00, 0xa1, 'a', 0x01, 0xa1, 'b'};
    std::ofstream output(path_, std::ios::binary);
    output.write(reinterpret_cast<const char*>(kModel), sizeof(kModel));
    if (!output) {
      throw std::runtime_error("Failed to write temporary RWKV tokenizer model");
    }
  }

  RwkvModelFile(const RwkvModelFile&) = delete;
  RwkvModelFile& operator=(const RwkvModelFile&) = delete;

  ~RwkvModelFile() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

void TestFlagSemantics() {
  std::unique_ptr<Tokenizer> tokenizer = Tokenizer::FromBlobJSON(kTokenizerJson);

  ExpectEqual(tokenizer->Encode("<special>"), std::vector<int32_t>{11}, "default special");
  ExpectEqual(tokenizer->Encode("<added>"), std::vector<int32_t>{12}, "default added");

  const EncodeOptions ignore_special = Options(EncodeFlags::kIgnoreSpecialTokens);
  ExpectEqual(tokenizer->Encode("<special>", ignore_special), kOrdinarySpecial, "ignore special");
  ExpectEqual(tokenizer->Encode("<added>", ignore_special), std::vector<int32_t>{12},
              "ignore special keeps non-special added token");
  ExpectEqual(tokenizer->Encode("<special><added>", ignore_special),
              Concatenate(kOrdinarySpecial, {12}), "mixed special-only policy");

  const EncodeOptions ignore_added = Options(EncodeFlags::kIgnoreAddedTokens);
  ExpectEqual(tokenizer->Encode("<special>", ignore_added), kOrdinarySpecial,
              "ignore all added handles special token");
  ExpectEqual(tokenizer->Encode("<added>", ignore_added), kOrdinaryAdded,
              "ignore all added handles non-special token");
  const std::vector<int32_t> ordinary_mixed = Concatenate(kOrdinarySpecial, kOrdinaryAdded);
  ExpectEqual(tokenizer->Encode("<special><added>", ignore_added), ordinary_mixed,
              "mixed all-added policy");
  ExpectEqual(tokenizer->Decode(ordinary_mixed), std::string("<special><added>"),
              "ordinary tokens round trip");

  const EncodeOptions both =
      Options(EncodeFlags::kIgnoreSpecialTokens | EncodeFlags::kIgnoreAddedTokens);
  ExpectEqual(tokenizer->Encode("<special><added>", both), ordinary_mixed,
              "combined flags equal all-added policy");

  const std::vector<int32_t> post_processed =
      tokenizer->Encode("<added>", Options(EncodeFlags::kIgnoreAddedTokens, true));
  ExpectEqual(post_processed, Concatenate({11}, kOrdinaryAdded),
              "post-processor and ignore policy are orthogonal");

  ExpectEqual(tokenizer->Encode("", ignore_added), std::vector<int32_t>{}, "empty single input");
  ExpectEqual(tokenizer->EncodeBatch(std::vector<std::string_view>{}, ignore_added),
              std::vector<std::vector<int32_t>>{}, "empty batch");
}

void TestBatchParity() {
  std::unique_ptr<Tokenizer> tokenizer = Tokenizer::FromBlobJSON(kTokenizerJson);
  const std::vector<std::string> texts = {"<special><added>", "", "<added><added>"};
  for (const EncodeFlags flags :
       {EncodeFlags::kNone, EncodeFlags::kIgnoreSpecialTokens, EncodeFlags::kIgnoreAddedTokens}) {
    const EncodeOptions options = Options(flags);
    std::vector<std::vector<int32_t>> expected;
    expected.reserve(texts.size());
    for (const auto& text : texts) {
      expected.push_back(tokenizer->Encode(text, options));
    }
    ExpectEqual(tokenizer->EncodeBatch(texts, options), expected, "batch/single parity");

    std::vector<std::string_view> text_views;
    text_views.reserve(texts.size());
    for (const std::string& text : texts) {
      text_views.push_back(text);
    }
    ExpectEqual(tokenizer->EncodeBatch(text_views, options), expected, "view batch/single parity");
  }
}

void TestBorrowedInputsAndExactLengths() {
  // The factory must parse exactly the selected bytes rather than requiring a NUL terminator or
  // reading the padding on either side of the view.
  std::string padded_json = "x";
  padded_json += kTokenizerJson;
  padded_json += "y";
  const std::string_view json_view(padded_json.data() + 1, padded_json.size() - 2);
  std::unique_ptr<Tokenizer> tokenizer = Tokenizer::FromBlobJSON(json_view);

  const std::string owned_text = "<added>";
  ExpectEqual(tokenizer->Encode(owned_text), std::vector<int32_t>{12}, "owning string input");
  ExpectEqual(tokenizer->Encode("<added>"), std::vector<int32_t>{12}, "literal input");

  const std::string padded_text = "x<added>y";
  const std::string_view text_view(padded_text.data() + 1, padded_text.size() - 2);
  ExpectEqual(tokenizer->Encode(text_view), std::vector<int32_t>{12},
              "non-NUL-terminated input view");
  ExpectEqual(tokenizer->TokenToId(text_view), 12, "borrowed token lookup");
  ExpectEqual(tokenizer->Encode(std::string_view{}), std::vector<int32_t>{},
              "default-constructed empty view");

  const std::vector<std::string> owning_batch = {"<special>", "", "<added>"};
  const std::vector<std::string_view> view_batch = {
      std::string_view(padded_text.data() + 1, padded_text.size() - 2),
      std::string_view{},
      std::string_view(owned_text),
  };
  const std::vector<std::vector<int32_t>> view_expected = {{12}, {}, {12}};
  ExpectEqual(tokenizer->EncodeBatch(view_batch), view_expected, "borrowed batch input");
  ExpectEqual(tokenizer->EncodeBatch(owning_batch),
              std::vector<std::vector<int32_t>>{{11}, {}, {12}}, "owning batch input");

  // A trailing embedded NUL is invalid JSON. Rejection proves that the factory forwarded the exact
  // length instead of treating the view as a C string and silently parsing only the prefix.
  std::string json_with_nul(kTokenizerJson);
  json_with_nul.push_back('\0');
  ExpectTokenizerError(
      [&] { static_cast<void>(Tokenizer::FromBlobJSON(std::string_view(json_with_nul))); },
      TokenizerErrorCode::kInvalidArgument, "embedded NUL reaches tokenizer parser");
  ExpectTokenizerError([] { static_cast<void>(Tokenizer::FromBlobJSON(std::string_view{})); },
                       TokenizerErrorCode::kInvalidArgument, "empty tokenizer JSON view");

  // TokenizerError must own its message even though its constructor borrows a view.
  std::string message = "borrowed error message";
  const TokenizerError error(TokenizerErrorCode::kInternal, message);
  message.assign("changed");
  ExpectEqual(std::string(error.what()), std::string("borrowed error message"),
              "tokenizer error owns message");
}

void TestErrorsAndStateIsolation() {
  std::unique_ptr<Tokenizer> tokenizer = Tokenizer::FromBlobJSON(kTokenizerJson);

  const EncodeFlags unknown_flag = static_cast<EncodeFlags>(1U << 31);
  ExpectTokenizerError(
      [&] { static_cast<void>(tokenizer->Encode("<special>", Options(unknown_flag))); },
      TokenizerErrorCode::kInvalidArgument, "unknown C++ flag");
  ExpectEqual(tokenizer->Encode("<special>"), std::vector<int32_t>{11},
              "default behavior after invalid flag");

  const std::string invalid_utf8(1, static_cast<char>(0xff));
  ExpectTokenizerError([&] { static_cast<void>(tokenizer->Encode(invalid_utf8)); },
                       TokenizerErrorCode::kInvalidArgument, "Rust-to-C++ invalid UTF-8 error");
  ExpectEqual(tokenizer->Encode("<added>"), std::vector<int32_t>{12},
              "default behavior after Rust error");

  ExpectTokenizerError([] { static_cast<void>(Tokenizer::FromBlobJSON("{")); },
                       TokenizerErrorCode::kInvalidArgument, "invalid tokenizer JSON");

  std::unique_ptr<Tokenizer> byte_bpe =
      Tokenizer::FromBlobByteLevelBPE(R"({"[UNK]": 0, "a": 1})", "");
  ExpectEqual(byte_bpe->Encode("a"), std::vector<int32_t>{1}, "default byte BPE encoding");
  ExpectEqual(byte_bpe->IdToToken(1), std::string("a"), "byte BPE token lookup");
  ExpectEqual(byte_bpe->Decode({1}), std::string("a"), "byte BPE decoding");
  ExpectEqual(byte_bpe->EncodeBatch(std::vector<std::string_view>{"a", "a"}),
              std::vector<std::vector<int32_t>>{{1}, {1}}, "default byte BPE batch encoding");
  ExpectTokenizerError(
      [&] { static_cast<void>(byte_bpe->Encode("a", Options(EncodeFlags::kIgnoreSpecialTokens))); },
      TokenizerErrorCode::kUnsupportedOperation, "non-JSON backend rejects ignore flags");
  ExpectTokenizerError(
      [&] {
        static_cast<void>(byte_bpe->EncodeBatch(std::vector<std::string_view>{"a"},
                                                Options(EncodeFlags::kIgnoreAddedTokens)));
      },
      TokenizerErrorCode::kUnsupportedOperation, "non-JSON backend rejects batch ignore flags");

  RwkvModelFile rwkv_model;
  const std::string rwkv_path = rwkv_model.path().string();
  const std::string padded_path = "x" + rwkv_path + "y";
  std::unique_ptr<Tokenizer> rwkv = Tokenizer::FromBlobRWKVWorld(
      std::string_view(padded_path.data() + 1, padded_path.size() - 2));
  const std::string padded_rwkv_text = "xaby";
  ExpectEqual(rwkv->Encode(std::string_view(padded_rwkv_text.data() + 1, 2)),
              std::vector<int32_t>{0, 1}, "borrowed RWKV encoding");
  ExpectEqual(rwkv->EncodeBatch(std::vector<std::string_view>{"ab", "a"}),
              std::vector<std::vector<int32_t>>{{0, 1}, {0}}, "default RWKV batch encoding");
  ExpectEqual(rwkv->Decode({0, 1}), std::string("ab"), "default RWKV decoding");
  ExpectEqual(rwkv->Decode({0, 1}, true), std::string("ab"), "RWKV has no special tokens");
  ExpectTokenizerError(
      [&] { static_cast<void>(rwkv->Encode("a", Options(EncodeFlags::kIgnoreSpecialTokens))); },
      TokenizerErrorCode::kUnsupportedOperation, "RWKV rejects ignore-special flag");
  ExpectTokenizerError(
      [&] {
        static_cast<void>(rwkv->EncodeBatch(std::vector<std::string_view>{"a"},
                                            Options(EncodeFlags::kIgnoreAddedTokens)));
      },
      TokenizerErrorCode::kUnsupportedOperation, "RWKV rejects batch ignore-added flag");
}

void TestOwnedTextLifetime() {
  TokenizerHandle handle = nullptr;
  TokenizerErrorMessage error{};
  const std::string_view json(kTokenizerJson);
  ExpectEqual(tokenizers_new_from_str(json.data(), json.size(), &handle, &error),
              TOKENIZERS_STATUS_OK, "create shared handle");

  // Both operations can have multiple outstanding results, even after the model is gone.
  const uint32_t ids[] = {11, 12};
  TokenizerTextResult full{}, plain{}, special{}, letter{};
  ExpectEqual(tokenizers_decode_owned(handle, ids, 2, 0, &full, &error), TOKENIZERS_STATUS_OK,
              "decode both added tokens");
  ExpectEqual(tokenizers_id_to_token_owned(handle, 11, &special, &error), TOKENIZERS_STATUS_OK,
              "look up a special token");
  ExpectEqual(tokenizers_decode_owned(handle, ids, 2, 1, &plain, &error), TOKENIZERS_STATUS_OK,
              "decode without special tokens");
  ExpectEqual(tokenizers_id_to_token_owned(handle, 8, &letter, &error), TOKENIZERS_STATUS_OK,
              "look up an ordinary token");
  tokenizers_free(handle);
  ExpectEqual(std::string(special.data, special.len), std::string("<special>"), "first lookup");
  tokenizers_free_text_result(&special);
  ExpectEqual(std::string(full.data, full.len), std::string("<special><added>"), "first result");
  tokenizers_free_text_result(&full);
  ExpectEqual(std::string(letter.data, letter.len), std::string("a"), "second lookup");
  tokenizers_free_text_result(&letter);
  ExpectEqual(std::string(plain.data, plain.len), std::string("<added>"), "second result");
  tokenizers_free_text_result(&plain);
}

void TestConcurrentReads() {
  auto tokenizer = Tokenizer::FromBlobJSON(kTokenizerJson);
  const Tokenizer& shared = *tokenizer;
  std::promise<void> start;
  const auto gate = start.get_future().share();
  std::vector<std::future<void>> workers;
  for (size_t i = 0; i < 8; ++i) {
    workers.push_back(std::async(std::launch::async, [&, i] {
      // Different lengths and special-token policies must not share output storage.
      const size_t count = 1 + 31 * i;
      std::vector<int32_t> ids(count, 8);
      ids.push_back(11);
      const std::string plain(count, 'a');
      const std::string full = plain + "<special>";
      const int32_t token_id = i % 2 == 0 ? 8 : 11;
      const std::string token = i % 2 == 0 ? "a" : "<special>";
      gate.wait();
      for (int round = 0; round < 128; ++round) {
        ExpectEqual(shared.IdToToken(token_id), token, "concurrent ID lookup");
        ExpectEqual(shared.IdToToken(-1), std::string(), "unknown ID");
        ExpectEqual(shared.TokenToId(token), token_id, "concurrent token lookup");
        ExpectEqual(shared.GetVocabSize(), size_t{13}, "concurrent vocabulary size");
        ExpectEqual(shared.Decode(ids), full, "concurrent default decode");
        ExpectEqual(shared.Decode(ids, true), plain, "concurrent skip-special decode");
        ExpectEqual(shared.Decode({}), std::string(), "concurrent empty decode");
        ExpectEqual(shared.Encode(full), ids, "encode during concurrent decode");
      }
    }));
  }
  start.set_value();
  for (auto& worker : workers) {
    worker.get();
  }
}

void TestConcurrentPolicies() {
  std::unique_ptr<Tokenizer> tokenizer = Tokenizer::FromBlobJSON(kTokenizerJson);
  const Tokenizer* shared_tokenizer = tokenizer.get();
  const std::vector<int32_t> ordinary_mixed = Concatenate(kOrdinarySpecial, kOrdinaryAdded);
  const std::vector<std::pair<EncodeFlags, std::vector<int32_t>>> policies = {
      {EncodeFlags::kNone, {11, 12}},
      {EncodeFlags::kIgnoreSpecialTokens, Concatenate(kOrdinarySpecial, {12})},
      {EncodeFlags::kIgnoreAddedTokens, ordinary_mixed},
  };

  std::promise<void> start;
  std::shared_future<void> gate = start.get_future().share();
  std::vector<std::future<void>> workers;
  workers.reserve(policies.size());
  for (const auto& [flags, expected] : policies) {
    workers.push_back(std::async(std::launch::async, [=] {
      gate.wait();
      const EncodeOptions options = Options(flags);
      for (size_t iteration = 0; iteration < 100; ++iteration) {
        ExpectEqual(shared_tokenizer->Encode("<special><added>", options), expected,
                    "concurrent single encode");
        ExpectEqual(
            shared_tokenizer->EncodeBatch(
                std::vector<std::string_view>{"<special><added>", "<special><added>"}, options),
            std::vector<std::vector<int32_t>>{expected, expected}, "concurrent batch encode");
      }
    }));
  }

  start.set_value();
  for (auto& worker : workers) {
    worker.get();
  }
  ExpectEqual(tokenizer->Encode("<special><added>"), std::vector<int32_t>({11, 12}),
              "default behavior after concurrent policies");
}

}  // namespace

int main() {
  try {
    TestFlagSemantics();
    TestBatchParity();
    TestBorrowedInputsAndExactLengths();
    TestErrorsAndStateIsolation();
    TestOwnedTextLifetime();
    TestConcurrentPolicies();
    TestConcurrentReads();
  } catch (const std::exception& error) {
    std::cerr << "tokenizers_cpp_tests failed: " << error.what() << std::endl;
    return 1;
  }

  std::cout << "tokenizers_cpp_tests passed" << std::endl;
  return 0;
}
