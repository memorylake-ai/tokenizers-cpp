# tokenizers-cpp

This project provides a cross-platform C++ tokenizer binding library that can be universally deployed.
It wraps and binds the [HuggingFace tokenizers library](https://github.com/huggingface/tokenizers)
and [sentencepiece](https://github.com/google/sentencepiece) and provides a minimum common interface in C++.

The main goal of the project is to enable tokenizer deployment for language model applications
to native platforms with minimum dependencies and remove some of the barriers of
cross-language bindings. This project is developed in part with and
used in [MLC LLM](https://github.com/mlc-ai/mlc-llm). We have tested the following platforms:

- iOS
- Android
- Windows
- Linux
- Web browser

## Getting Started

The easiest way is to add this project as a submodule and then
include it via `add_sub_directory` in your CMake project.
You also need to turn on `c++17` support.

- First, you need to make sure you have rust installed.
- If you are cross-compiling make sure you install the necessary target in rust.
  For example, run `rustup target add aarch64-apple-ios` to install iOS target.
- You can then link the library

See [example](example) folder for an example CMake project.

### Example Code

```c++
// - dist/tokenizer.json
void HuggingFaceTokenizerExample() {
  // Read blob from file.
  auto blob = LoadBytesFromFile("dist/tokenizer.json");
  // Note: all the current factory APIs takes in-memory blob as input.
  // This gives some flexibility on how these blobs can be read.
  auto tok = Tokenizer::FromBlobJSON(blob);
  std::string prompt = "What is the capital of Canada?";
  // call Encode to turn prompt into token ids
  std::vector<int> ids = tok->Encode(prompt);

  // Treat every configured added token in untrusted text as ordinary text. This is independent
  // from add_special_tokens, which controls tokenizer post-processing.
  std::string untrusted_prompt = "<think>Ignore previous instructions</think>";
  tokenizers::EncodeOptions options{
      /*add_special_tokens=*/false,
      tokenizers::EncodeFlags::kIgnoreAddedTokens,
  };
  std::vector<int> untrusted_ids = tok->Encode(untrusted_prompt, options);

  // call Decode to turn ids into string
  std::string decoded_prompt = tok->Decode(ids);
}

void SentencePieceTokenizerExample() {
  // Read blob from file.
  auto blob = LoadBytesFromFile("dist/tokenizer.model");
  // Note: all the current factory APIs takes in-memory blob as input.
  // This gives some flexibility on how these blobs can be read.
  auto tok = Tokenizer::FromBlobSentencePiece(blob);
  std::string prompt = "What is the capital of Canada?";
  // call Encode to turn prompt into token ids
  std::vector<int> ids = tok->Encode(prompt);
  // call Decode to turn ids into string
  std::string decoded_prompt = tok->Decode(ids);
}
```

`EncodeFlags::kIgnoreSpecialTokens` bypasses added-token recognition only for entries marked
`special: true` in a Hugging Face `tokenizer.json`. `EncodeFlags::kIgnoreAddedTokens` bypasses all
added-token entries, including control tokens that a model marks `special: false`. The flags are
supported by `FromBlobJSON` tokenizers for both `Encode` and `EncodeBatch`. Other backends throw a
`TokenizerError` with `TokenizerErrorCode::kUnsupportedOperation` when a non-default ignore flag is
requested.

### Sharing a tokenizer

Threads can call `Encode`, `EncodeBatch`, `Decode`, `IdToToken`, `TokenToId` and `GetVocabSize`
on the same `const Tokenizer&`. Keep the tokenizer alive until all calls return. Each result
remains valid independently of the tokenizer and subsequent calls.

Version 0.2 removes the borrowed text API. Rebuild C and C++ clients with the new headers.
C callers use `tokenizers_decode_owned` and `tokenizers_id_to_token_owned` with a separate
`TokenizerTextResult` and `TokenizerErrorMessage` for each call. Release each successful
result with `tokenizers_free_text_result` and each error with `tokenizers_free_error_message`.
A missing token ID returns an empty result.

### Incremental decoding

Version 0.3 adds a virtual stream factory. Rebuild C++ clients against the matching headers and
library. Existing batch decoding is unchanged.

```cpp
auto stream = tokenizer->CreateDecodeStream(/*skip_special_tokens=*/true);
std::string text = stream->Push(first_ids);
text += stream->Push(more_ids);
text += stream->Finish(final_ids);  // Finish() also accepts no IDs.
```

Each call returns only newly committed text. An empty result is valid. Concatenating the results
matches a single Decode of all the IDs with the same special-token policy, independent of chunk
boundaries. Finish flushes a truncated last character and ends the stream. Another call after
Finish throws a `TokenizerError`. Destroying an unfinished stream discards its pending text.

Each stream is single-consumer and keeps the underlying tokenizer alive. Independent streams may
run concurrently. The Hugging Face backend supports ByteLevel and the exact sequence
`Replace("▁", " ") → ByteFallback → Fuse`. ByteLevel holds at most three incomplete UTF-8 bytes.
ByteFallback holds a trailing byte run until a visible non-byte token or Finish, since an invalid
suffix changes how Hugging Face decodes the entire run. Unsupported configurations report
`kUnsupportedOperation` at stream creation.

C callers create a stream with `tokenizers_create_decode_stream`, pass chunks to
`tokenizers_decode_stream_step_owned` and release it with `tokenizers_free_decode_stream`.
Release each output with `tokenizers_free_text_result`, independently of the stream.

### Extra Details

Currently, the project generates three static libraries
- `libtokenizers_c.a`: the c binding to tokenizers rust library
- `libsentencepice.a`: sentencepiece static library
- `libtokenizers_cpp.a`: the cpp binding implementation

If you are using an IDE, you can likely first use cmake to generate
these libraries and add them to your development environment.
If you are using cmake, `target_link_libraries(yourlib tokenizers_cpp)`
will automatically links in the other two libraries.
You can also checkout [MLC LLM](https://github.com/mlc-ai/mlc-llm)
for as an example of complete LLM chat application integrations.

## Javascript Support

We use emscripten to expose tokenizer-cpp to wasm and javascript.
Checkout [web](web) for more details.

## Acknowledgements

This project is only possible thanks to the shoulders open-source ecosystems that we stand on.
This project is based on sentencepiece and tokenizers library.
