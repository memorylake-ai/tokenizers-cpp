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

// Synthetic vocabularies keep the public API regression tests independent of
// checkpoint downloads. Compare every possible split, including empty chunks.
using Ids = std::vector<int32_t>;

void CheckSplits(const Tokenizer& tokenizer, const Ids& ids, bool skip) {
  for (size_t end = 0; end <= ids.size(); ++end) {
    const auto last = ids.begin() + end;
    const auto expected = tokenizer.Decode(Ids(ids.begin(), last), skip);
    for (size_t first = 0; first <= end; ++first) {
      for (size_t second = first; second <= end; ++second) {
        auto stream = tokenizer.CreateDecodeStream(skip);
        std::string text = stream->Push(Ids(ids.begin(), ids.begin() + first));
        ExpectEqual(expected.compare(0, text.size(), text), 0, "first chunk is stable");
        text += stream->Push(Ids(ids.begin() + first, ids.begin() + second));
        ExpectEqual(expected.compare(0, text.size(), text), 0, "second chunk is stable");
        text += stream->Finish(Ids(ids.begin() + second, last));
        ExpectEqual(text, expected, "any chunking matches whole-sequence decode");
      }
    }
  }
}

constexpr const char* kBytesJson = R"json({
  "model":{"type":"BPE","merges":[],"vocab":{
    "A":0,"B":1,"ðŁĴ":2,"»":3,"ï¿½":4,"ÿ":5,"ĠðŁĴ":6,"Ā":7,
    "<0x41>":8,"ð":9,"Ł":10,"Ĵ":11,"ï":12,"¿":13,"½":14
  }},
  "added_tokens":[
    {"id":15,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,
     "normalized":false,"special":true},
    {"id":16,"content":"Ġ💻","single_word":false,"lstrip":false,"rstrip":false,
     "normalized":false,"special":false}
  ],
  "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
})json";

void TestByteLevelStream() {
  const auto tokenizer = Tokenizer::FromBlobJSON(kBytesJson);
  auto stream = tokenizer->CreateDecodeStream(true);
  ExpectEqual(stream->Push({}), std::string(), "empty push");
  ExpectEqual(stream->Push({4}), std::string("�"), "literal U+FFFD is already complete");
  ExpectEqual(stream->Push({12, 13}), std::string(), "partial EF BF waits");
  ExpectEqual(stream->Push({14}), std::string("�"), "split literal U+FFFD");
  ExpectEqual(stream->Push({5, 3}), std::string("��"), "FF and a stray continuation are invalid");
  ExpectEqual(stream->Push({6}), std::string(" "), "space before an unfinished character");
  ExpectEqual(stream->Push({15}), std::string(), "a skipped token cannot break a character");
  ExpectEqual(stream->Push({3, 1}), std::string("💻B"), "continuation and ordinary text");
  ExpectEqual(stream->Push({7}), std::string(1, '\0'), "embedded NUL");
  ExpectEqual(stream->Push({8}), std::string("<0x41>"), "hex spelling is ordinary ByteLevel text");
  ExpectEqual(stream->Push({0, 16}), std::string("AĠ💻"),
              "literal bytes of the entire added token");
  ExpectEqual(stream->Push({2}), std::string(), "F0 9F 92 waits");
  ExpectEqual(stream->Finish(), std::string("�"), "incomplete UTF-8 flushes once");
  ExpectTokenizerError([&] { stream->Push({1}); }, TokenizerErrorCode::kInvalidArgument,
                       "push after finish");
  ExpectTokenizerError([&] { stream->Finish(); }, TokenizerErrorCode::kInvalidArgument,
                       "finish twice");
  for (bool skip : {false, true}) {
    CheckSplits(*tokenizer, {4, 9, 10, 15, 11, 3, 7, 2, -1, 3, 5, 0, 12, 13, 14}, skip);
  }

  auto byte_bpe = Tokenizer::FromBlobByteLevelBPE(R"({"ðŁĴ":0,"»":1})", "");
  auto detached = byte_bpe->CreateDecodeStream();
  ExpectEqual(detached->Push({0}), std::string(), "legacy BPE waits for the last byte");
  byte_bpe.reset();
  ExpectEqual(detached->Finish({1}), std::string("💻"), "stream owns its tokenizer");
}

constexpr const char* kFallbackJson = R"json({
  "model":{"type":"BPE","byte_fallback":true,"merges":[],"vocab":{
    "A":0,"B":1,"▁":2,"_":3,"▁B":4,"<0xF0>":5,"<0x9F>":6,"<0x92>":7,"<0xBB>":8,
    "<0x41>":9,"<0xFF>":10,"<0xE2>":11,"<0x96>":12,"<0x81>":13,"�":14,"<0xbb>":15
  }},
  "added_tokens":[{"id":16,"content":"<s>","single_word":false,"lstrip":false,
    "rstrip":false,"normalized":false,"special":true}],
  "decoder":{"type":"Sequence","decoders":[
    {"type":"Replace","pattern":{"String":"▁"},"content":" "},
    {"type":"ByteFallback"},{"type":"Fuse"}
  ]}
})json";

void TestByteFallbackStream() {
  const auto tokenizer = Tokenizer::FromBlobJSON(kFallbackJson);
  auto stream = tokenizer->CreateDecodeStream(true);
  ExpectEqual(stream->Push({0, 2, 3, 4, 14}), std::string("A _ B�"), "marker vs underscore");
  ExpectEqual(stream->Push({0, 5, 6}), std::string("A"), "emit up to byte run");
  ExpectEqual(stream->Push({7, 8}), std::string(), "a complete scalar can still be revised");
  ExpectEqual(stream->Push({16, 5}), std::string(), "skipped special keeps the run open");
  ExpectEqual(stream->Push({1, 11, 12, 13}), std::string("�����B"), "whole invalid run");
  ExpectEqual(stream->Finish(), std::string("▁"), "Replace runs before ByteFallback");
  auto keep = tokenizer->CreateDecodeStream(false);
  ExpectEqual(keep->Push({5, 6, 7, 8, 16, 5}), std::string("💻<s>"), "visible boundary");
  ExpectEqual(keep->Finish(), std::string("�"), "end with a truncated scalar");
  auto ascii = tokenizer->CreateDecodeStream();
  ExpectEqual(ascii->Push({0, 9}), std::string("A"), "ordinary A vs <0x41>");
  ExpectEqual(ascii->Finish({5}), std::string("��"), "an invalid run includes its ASCII byte");
  for (bool skip : {false, true}) {
    CheckSplits(*tokenizer, {0, 5, 6, 7, 8, 16, 5, 6, 7, 15, 4, 11, 12, 13, 10}, skip);
  }
}

void TestUnsupportedStreamsKeepBatchDecode() {
  // These real decoder shapes change their output at the beginning of a string.
  const auto check = [](const std::string& decoder, const Ids& ids, const std::string& expected) {
    const auto tokenizer = Tokenizer::FromBlobJSON(
        R"({"model":{"type":"BPE","merges":[],"vocab":{"▁Hello":0,"▁world":1,"▁again":2,"walk":3,"##ing":4}},"decoder":)" +
        decoder + "}");
    ExpectEqual(tokenizer->Decode(ids), expected, "context-sensitive full decode");
    ExpectTokenizerError([&] { tokenizer->CreateDecodeStream(); },
                         TokenizerErrorCode::kUnsupportedOperation, "unsupported decoder");
    ExpectEqual(tokenizer->Decode(ids), expected, "decode after unsupported stream");
  };
  check(R"({"type":"WordPiece","prefix":"##","cleanup":true})", {3, 4}, "walking");
  check(R"({"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true})",
        {0, 1, 2}, "Hello world again");
  check(R"({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
      {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]})",
        {0, 1, 2}, "Hello world again");
  check(R"({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":"_"},
      {"type":"ByteFallback"},{"type":"Fuse"}]})",
        {0, 1}, "_Hello_world");
}

void TestConcurrentStreams() {
  const auto tokenizer = Tokenizer::FromBlobJSON(kFallbackJson);
  std::vector<std::future<void>> futures;
  for (int i = 0; i < 8; ++i) {
    futures.emplace_back(std::async(std::launch::async, [&, skip = i % 2 == 0] {
      for (int j = 0; j < 64; ++j) {
        auto stream = tokenizer->CreateDecodeStream(skip);
        std::string text = stream->Push({5, 6, 7, 8});
        text += stream->Finish({16, 5});
        ExpectEqual(text, tokenizer->Decode({5, 6, 7, 8, 16, 5}, skip), "concurrent stream");
      }
    }));
  }
  for (auto& future : futures) future.get();
}

void TestDecodeStreamCAbi() {
  TokenizerHandle tokenizer = nullptr;
  TokenizerErrorMessage error{};
  TokenizerDecodeStreamHandle stream = nullptr;
  TokenizerTextResult text{};
  ExpectEqual(tokenizers_create_decode_stream(nullptr, 0, &stream, &error),
              TOKENIZERS_STATUS_INVALID_ARGUMENT, "null tokenizer");
  tokenizers_free_error_message(&error);
  ExpectEqual(
      tokenizers_new_from_str(kBytesJson, std::string_view(kBytesJson).size(), &tokenizer, &error),
      TOKENIZERS_STATUS_OK, "create C tokenizer");
  ExpectEqual(tokenizers_create_decode_stream(tokenizer, 0, &stream, &error), TOKENIZERS_STATUS_OK,
              "create C stream");
  tokenizers_free(tokenizer);
  ExpectEqual(tokenizers_decode_stream_step_owned(stream, nullptr, 1, 0, &text, &error),
              TOKENIZERS_STATUS_INVALID_ARGUMENT, "null non-empty input");
  tokenizers_free_error_message(&error);
  const uint32_t ids[] = {0, 7, 2};
  ExpectEqual(tokenizers_decode_stream_step_owned(stream, ids, 3, 0, &text, &error),
              TOKENIZERS_STATUS_OK, "push C stream");
  TokenizerTextResult tail{};
  ExpectEqual(tokenizers_decode_stream_step_owned(stream, nullptr, 0, 1, &tail, &error),
              TOKENIZERS_STATUS_OK, "finish C stream");
  tokenizers_free_decode_stream(stream);
  ExpectEqual(std::string(text.data, text.len), std::string("A\0", 2), "independent C output");
  ExpectEqual(std::string(tail.data, tail.len), std::string("�"), "independent C tail");
  tokenizers_free_text_result(&text);
  tokenizers_free_text_result(&tail);
  tokenizers_free_decode_stream(nullptr);
}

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
  ExpectTokenizerError([&] { rwkv->CreateDecodeStream(); },
                       TokenizerErrorCode::kUnsupportedOperation, "RWKV stream");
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
    TestByteLevelStream();
    TestByteFallbackStream();
    TestUnsupportedStreamsKeepBatchDecode();
    TestConcurrentStreams();
    TestDecodeStreamCAbi();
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
