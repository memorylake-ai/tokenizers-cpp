/*!
 *  Copyright (c) 2023 by Contributors
 * \file tokenizers_c.h
 * \brief C binding to tokenizers rust library
 */
#ifndef TOKENIZERS_C_H_
#define TOKENIZERS_C_H_

// The C API
#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

/*!
 * \brief Immutable tokenizer shared by all reads, including concurrent calls.
 *
 * Use separate output and error storage per call. Keep the handle alive until all calls
 * return. Results own their buffers independently of the handle and of each other.
 */
typedef const struct TokenizerWrapper* TokenizerHandle;

/*! \brief Status returned by failable tokenizer C API calls. */
typedef enum {
  TOKENIZERS_STATUS_OK = 0,
  TOKENIZERS_STATUS_INVALID_ARGUMENT = 1,
  TOKENIZERS_STATUS_UNSUPPORTED = 2,
  TOKENIZERS_STATUS_INTERNAL = 3,
} TokenizerStatus;

typedef uint32_t TokenizerEncodeFlags;

/*! \brief Preserve recognition of every configured added token. */
#define TOKENIZERS_ENCODE_FLAG_NONE ((TokenizerEncodeFlags)0)
/*! \brief Encode added tokens marked special as ordinary input text. */
#define TOKENIZERS_ENCODE_FLAG_IGNORE_SPECIAL_TOKENS ((TokenizerEncodeFlags)1 << 0)
/*! \brief Encode every added token as ordinary input text. */
#define TOKENIZERS_ENCODE_FLAG_IGNORE_ADDED_TOKENS ((TokenizerEncodeFlags)1 << 1)

/*! \brief Rust-owned token IDs returned by an encode call. */
typedef struct {
  uint32_t* token_ids;
  size_t len;
} TokenizerEncodeResult;

/*!
 * \brief Rust-owned UTF-8 bytes returned by decoding or token lookup.
 *
 * Empty results have null data and zero length. Read exactly len bytes, then pass the
 * unchanged result to tokenizers_free_text_result. The bytes need not be NUL-terminated.
 */
typedef struct {
  char* data;
  size_t len;
  size_t capacity;
} TokenizerTextResult;

/*! \brief Rust-owned error text returned when a failable call does not succeed. */
typedef struct {
  char* data;
  size_t len;
} TokenizerErrorMessage;

/*!
 * \brief Construct a Hugging Face JSON tokenizer.
 *
 * On success, ownership of out_handle passes to the caller. On failure, out_error must be released
 * with tokenizers_free_error_message.
 */
TokenizerStatus tokenizers_new_from_str(const char* json, size_t len, TokenizerHandle* out_handle,
                                        TokenizerErrorMessage* out_error);

TokenizerStatus byte_level_bpe_tokenizers_new_from_str(const char* vocab, size_t vocab_len,
                                                       const char* merges, size_t merges_len,
                                                       const char* added_tokens,
                                                       size_t added_tokens_len,
                                                       TokenizerHandle* out_handle,
                                                       TokenizerErrorMessage* out_error);

/*!
 * \brief Encode one UTF-8 string with per-call post-processing and added-token controls.
 *
 * The caller releases a successful out_result with tokenizers_free_encode_results and a failed
 * out_error with tokenizers_free_error_message.
 */
TokenizerStatus tokenizers_encode(TokenizerHandle handle, const char* data, size_t len,
                                  int add_special_tokens, TokenizerEncodeFlags flags,
                                  TokenizerEncodeResult* out_result,
                                  TokenizerErrorMessage* out_error);

/*! \brief Encode a batch using one common set of flags for every sequence. */
TokenizerStatus tokenizers_encode_batch(TokenizerHandle handle, const char* const* data,
                                        const size_t* len, size_t num_seqs, int add_special_tokens,
                                        TokenizerEncodeFlags flags,
                                        TokenizerEncodeResult* out_results,
                                        TokenizerErrorMessage* out_error);

void tokenizers_free_encode_results(TokenizerEncodeResult* results, size_t num_seqs);

void tokenizers_free_error_message(TokenizerErrorMessage* error);

/*! \brief Decode IDs into an independent string. */
TokenizerStatus tokenizers_decode_owned(TokenizerHandle handle, const uint32_t* ids, size_t len,
                                        int skip_special_tokens, TokenizerTextResult* out_result,
                                        TokenizerErrorMessage* out_error);

/*! \brief Owned mutable stream. Do not use one handle from concurrent calls. */
typedef struct TokenizerDecodeStream* TokenizerDecodeStreamHandle;

/*! \brief A successful stream keeps the shared tokenizer alive until freed. */
TokenizerStatus tokenizers_create_decode_stream(TokenizerHandle handle, int skip_special_tokens,
                                                TokenizerDecodeStreamHandle* out_stream,
                                                TokenizerErrorMessage* out_error);

/*!
 * \brief Consume a chunk, flushing all remaining text when is_final is nonzero.
 *
 * A null ids pointer is allowed only when len is zero. Release each independent
 * result with tokenizers_free_text_result. Once finalized, further steps fail.
 */
TokenizerStatus tokenizers_decode_stream_step_owned(TokenizerDecodeStreamHandle stream,
                                                    const uint32_t* ids, size_t len, int is_final,
                                                    TokenizerTextResult* out_result,
                                                    TokenizerErrorMessage* out_error);

/*! \brief Release an idle stream, discarding any pending output. Accepts null. */
void tokenizers_free_decode_stream(TokenizerDecodeStreamHandle stream);

/*! \brief Look up a token's literal text. An unknown ID succeeds with an empty result. */
TokenizerStatus tokenizers_id_to_token_owned(TokenizerHandle handle, uint32_t id,
                                             TokenizerTextResult* out_result,
                                             TokenizerErrorMessage* out_error);

void tokenizers_free_text_result(TokenizerTextResult* result);

void tokenizers_get_vocab_size(TokenizerHandle handle, size_t* size);

// tokenizers_token_to_id stores -1 to *id if the token is not in the vocab
void tokenizers_token_to_id(TokenizerHandle handle, const char* token, size_t len, int32_t* id);

void tokenizers_free(TokenizerHandle handle);

#ifdef __cplusplus
}
#endif
#endif  // TOKENIZERS_C_H_
