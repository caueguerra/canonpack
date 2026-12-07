#ifndef CANONPACK_H
#define CANONPACK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CanonpackSyncStats {
    uint64_t archive_bytes_downloaded;
    uint64_t http_requests;
    uint64_t total_chunks;
    uint64_t reused_chunks;
    uint64_t reused_raw_bytes;
    uint64_t reflinked_files;
    uint64_t fetched_blocks;
    uint64_t total_blocks;
    int32_t  sig_verified;
} CanonpackSyncStats;

/* Thread-local UTF-8 error message from the last failed call (empty string on success). */
const char *canonpack_last_error(void);

/* Static UTF-8 version string (e.g. "0.6.0"). */
const char *canonpack_version(void);

/* Pack `src_dir` into `out_cpk`. Returns 0 on success, non-zero on error.
 * `level <= 0` defaults to 19. `sign_key_path` may be NULL. */
int canonpack_pack(
    const char *src_dir,
    const char *out_cpk,
    int level,
    int cdc_avg_kb,
    int dict_chunks,
    int fn_order,
    const char *sign_key_path
);

/* Extract local `arc_path` into `out_dir`. `pubkey_path` and `prefix` may be NULL. */
int canonpack_unpack(
    const char *arc_path,
    const char *out_dir,
    const char *pubkey_path,
    const char *prefix,
    int reflink,
    int atomic
);

/* Incrementally sync remote HTTP/HTTPS or local `.cpk` into `out_dir`, reusing chunks from `base_dir`.
 * `base_dir`, `pubkey_path`, `prefix`, and `out_stats` may be NULL. */
int canonpack_sync(
    const char *url_or_path,
    const char *base_dir,
    const char *out_dir,
    const char *pubkey_path,
    const char *prefix,
    int reflink,
    int atomic,
    CanonpackSyncStats *out_stats
);

/* Create a zero-cache delta archive (`old_dir -> new_dir`) at `out_cpk`. `sign_key_path` may be NULL. */
int canonpack_diff(
    const char *old_dir,
    const char *new_dir,
    const char *out_cpk,
    int level,
    const char *sign_key_path
);

/* Apply an explicit delta archive against `old_dir` into `out_dir`. `pubkey_path` may be NULL. */
int canonpack_apply(
    const char *old_dir,
    const char *upd_cpk,
    const char *out_dir,
    const char *pubkey_path,
    int reflink,
    int atomic
);

/* Verify archive integrity (and Ed25519 signature if `pubkey_path != NULL`). */
int canonpack_verify(
    const char *arc_path,
    const char *pubkey_path
);

#ifdef __cplusplus
}
#endif

#endif /* CANONPACK_H */
