#include <emscripten.h>
#include <emscripten/bind.h>
#include <tokenizers_cpp.h>

#include <memory>

namespace {

std::unique_ptr<tokenizers::Tokenizer> FromBlobJSONForWeb(const std::string& blob) {
  return tokenizers::Tokenizer::FromBlobJSON(blob);
}

std::unique_ptr<tokenizers::Tokenizer> FromBlobByteLevelBPEForWeb(const std::string& vocab,
                                                                  const std::string& merges,
                                                                  const std::string& added_tokens) {
  return tokenizers::Tokenizer::FromBlobByteLevelBPE(vocab, merges, added_tokens);
}

std::unique_ptr<tokenizers::Tokenizer> FromBlobSentencePieceForWeb(const std::string& blob) {
  return tokenizers::Tokenizer::FromBlobSentencePiece(blob);
}

}  // namespace

emscripten::val vecIntToView(const std::vector<int>& vec) {
  return emscripten::val(emscripten::typed_memory_view(vec.size(), vec.data()));
}

EMSCRIPTEN_BINDINGS(tokenizers) {
  emscripten::register_vector<int>("VectorInt");
  emscripten::function("vecIntToView", &vecIntToView);
  emscripten::function("vecIntFromJSArray",
                       emscripten::select_overload<std::vector<int>(const emscripten::val&)>(
                           &emscripten::vecFromJSArray));

  emscripten::class_<tokenizers::Tokenizer>("Tokenizer")
      .smart_ptr<std::shared_ptr<tokenizers::Tokenizer>>("Tokenizer")
      .class_function("FromBlobJSON", &FromBlobJSONForWeb)
      .class_function("FromBlobByteLevelBPE", &FromBlobByteLevelBPEForWeb)
      .class_function("FromBlobSentencePiece", &FromBlobSentencePieceForWeb)
      .function("Encode", emscripten::optional_override(
                              [](const tokenizers::Tokenizer& tokenizer, const std::string& text) {
                                return tokenizer.Encode(text);
                              }))
      .function("Decode", emscripten::optional_override([](const tokenizers::Tokenizer& tokenizer,
                                                           const std::vector<int32_t>& ids) {
                  return tokenizer.Decode(ids);
                }))
      .function("GetVocabSize", &tokenizers::Tokenizer::GetVocabSize)
      .function("IdToToken", &tokenizers::Tokenizer::IdToToken);
}
