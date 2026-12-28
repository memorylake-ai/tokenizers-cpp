/*!
 *  Copyright (c) 2023 by Contributors
 * \file sentencepiece_tokenizer.cc
 * \brief Sentencepice tokenizer
 */
#include <sentencepiece_processor.h>
#include <tokenizers_cpp.h>

#include <cassert>

namespace tokenizers {

class SentencePieceTokenizer : public Tokenizer {
 public:
  explicit SentencePieceTokenizer(std::string_view model_blob) {
    sentence_piece_.LoadFromSerializedProto(
        absl::string_view(model_blob.data(), model_blob.size()));
  }

  std::vector<int32_t> EncodeImpl(std::string_view text, const EncodeOptions& options) const final {
    // SentencePiece has no equivalent post-processor setting. Common dispatch rejects any
    // non-default added-token policy before this backend is entered.
    (void)options;
    std::vector<int32_t> tokens;
    sentence_piece_.Encode(absl::string_view(text.data(), text.size()), &tokens).IgnoreError();
    return tokens;
  }

  std::string Decode(const std::vector<int32_t>& ids, bool /*skip_special_tokens*/) const final {
    std::string text;
    sentence_piece_.Decode(ids, &text).IgnoreError();
    return text;
  }

  size_t GetVocabSize() const final {
    auto size = sentence_piece_.GetPieceSize();
    assert(size > 0);
    return size;
  }

  std::string IdToToken(int32_t id) const final { return sentence_piece_.IdToPiece(id); }

  int32_t TokenToId(std::string_view token) const final {
    return sentence_piece_.PieceToId(absl::string_view(token.data(), token.size()));
  }

 private:
  // the tokenizer
  sentencepiece::SentencePieceProcessor sentence_piece_;
};

std::unique_ptr<Tokenizer> Tokenizer::FromBlobSentencePiece(std::string_view model_blob) {
  return std::make_unique<SentencePieceTokenizer>(model_blob);
}

}  // namespace tokenizers
