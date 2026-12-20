/*
 * Ferraid differential-test oracle driver wrapping unmodified upstream
 * Intel ISA-L (`erasure_code/ec_base.c`).
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Protocol: little-endian binary frames on stdin/stdout, processed in a loop
 * until EOF on stdin so a test suite can execute many cases in one process.
 *
 * Commands:
 *   OP_ENCODE (0x01):
 *     req:  u8 opcode=1
 *           u8 num_data (1..=255)
 *           u8 data_slots[num_data] (unique, 0..=254)
 *           u8 num_parity (1..=3)
 *           u8 parity_kinds[num_parity] (unique, 0=P, 1=Q, 2=R)
 *           u32_le len (1..=MAX_SHARD_LEN)
 *           u8 data_bytes[num_data * len]
 *     resp: u8 status (0 = ok, nonzero = error)
 *           u8 parity_bytes[num_parity * len]   (only if status == 0)
 *
 *   OP_RECONSTRUCT (0x02):
 *     req:  u8 opcode=2
 *           u8 num_data (1..=255)
 *           u8 data_slots[num_data] (unique, 0..=254)
 *           u8 num_parity (1..=3)
 *           u8 parity_kinds[num_parity] (unique, 0=P, 1=Q, 2=R)
 *           u32_le len (1..=MAX_SHARD_LEN)
 *           u8 num_present (num_data..=num_data+num_parity)
 *           struct { u8 tag; u8 id; } present_ids[num_present]
 *               (tag: 0 = data slot, 1 = parity kind)
 *           u8 present_bytes[num_present * len]
 *           u8 num_missing (0..=num_parity)
 *           struct { u8 tag; u8 id; } missing_ids[num_missing]
 *     resp: u8 status (0 = ok, nonzero = error)
 *           u8 recovered_bytes[num_missing * len] (only if status == 0)
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "erasure_code.h"

#define OP_ENCODE      1u
#define OP_RECONSTRUCT 2u

#define TAG_DATA   0u
#define TAG_PARITY 1u

#define MAX_DATA_DISKS 255
#define MAX_DATA_SLOT  254
#define MAX_PARITY     3
#define MAX_SHARD_LEN  (16u * 1024u * 1024u)

#define STATUS_OK          0u
#define STATUS_BAD_INPUT   1u
#define STATUS_SINGULAR    2u
#define STATUS_OOM         3u
#define STATUS_UNKNOWN_OP  4u

typedef struct {
        uint8_t tag;
        uint8_t id;
} shard_id_t;

static bool
read_exact(void *buf, size_t n)
{
        if (n == 0)
                return true;
        return fread(buf, 1, n, stdin) == n;
}

static bool
write_exact(const void *buf, size_t n)
{
        if (n == 0)
                return true;
        return fwrite(buf, 1, n, stdout) == n;
}

static bool
read_u8(uint8_t *out)
{
        return read_exact(out, 1);
}

static bool
read_u32_le(uint32_t *out)
{
        uint8_t b[4];
        if (!read_exact(b, 4))
                return false;
        *out = ((uint32_t)b[0]) | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) |
               ((uint32_t)b[3] << 24);
        return true;
}

static bool
send_status(uint8_t status)
{
        return write_exact(&status, 1) && fflush(stdout) == 0;
}

static int
find_data_index(const uint8_t *data_slots, int num_data, uint8_t slot)
{
        for (int i = 0; i < num_data; i++) {
                if (data_slots[i] == slot)
                        return i;
        }
        return -1;
}

static bool
has_parity_kind(const uint8_t *parity_kinds, int num_parity, uint8_t kind)
{
        for (int i = 0; i < num_parity; i++) {
                if (parity_kinds[i] == kind)
                        return true;
        }
        return false;
}

static bool
read_topology(uint8_t *num_data_out, uint8_t data_slots[MAX_DATA_DISKS], uint8_t *num_parity_out,
              uint8_t parity_kinds[MAX_PARITY], uint32_t *len_out, bool *valid_out)
{
        uint8_t num_data = 0;
        uint8_t num_parity = 0;
        uint32_t len = 0;
        bool valid = true;

        if (!read_u8(&num_data))
                return false;
        if (num_data == 0) {
                *valid_out = false;
                return false;
        }
        if (!read_exact(data_slots, num_data))
                return false;

        bool seen_data[256] = {false};
        for (uint32_t i = 0; i < num_data; i++) {
                if (data_slots[i] > MAX_DATA_SLOT || seen_data[data_slots[i]])
                        valid = false;
                seen_data[data_slots[i]] = true;
        }

        if (!read_u8(&num_parity))
                return false;
        if (num_parity == 0 || num_parity > MAX_PARITY) {
                *valid_out = false;
                return false;
        }
        if (!read_exact(parity_kinds, num_parity))
                return false;

        bool seen_parity[MAX_PARITY] = {false};
        for (uint32_t i = 0; i < num_parity; i++) {
                if (parity_kinds[i] >= MAX_PARITY || seen_parity[parity_kinds[i]])
                        valid = false;
                seen_parity[parity_kinds[i]] = true;
        }

        if (!read_u32_le(&len))
                return false;
        if (len == 0 || len > MAX_SHARD_LEN) {
                *valid_out = false;
                return false;
        }

        *num_data_out = num_data;
        *num_parity_out = num_parity;
        *len_out = len;
        *valid_out = valid;
        return true;
}

static int
compute_k_span(const uint8_t *data_slots, int num_data)
{
        uint8_t max_slot = 0;
        for (int i = 0; i < num_data; i++) {
                if (data_slots[i] > max_slot)
                        max_slot = data_slots[i];
        }
        return (int)max_slot + 1;
}

static bool
handle_encode(void)
{
        uint8_t num_data = 0;
        uint8_t data_slots[MAX_DATA_DISKS];
        uint8_t num_parity = 0;
        uint8_t parity_kinds[MAX_PARITY];
        uint32_t len = 0;
        bool valid = false;

        if (!read_topology(&num_data, data_slots, &num_parity, parity_kinds, &len, &valid)) {
                (void)send_status(STATUS_BAD_INPUT);
                return false;
        }

        int k = (int)num_data;
        int p = (int)num_parity;
        size_t shard_len = (size_t)len;
        size_t data_total = (size_t)k * shard_len;
        size_t out_total = (size_t)p * shard_len;

        uint8_t *data_buf = malloc(data_total);
        uint8_t *out_buf = malloc(out_total);
        if (!data_buf || !out_buf) {
                free(data_buf);
                free(out_buf);
                (void)send_status(STATUS_OOM);
                return false;
        }

        if (!read_exact(data_buf, data_total)) {
                free(data_buf);
                free(out_buf);
                return false;
        }

        if (!valid) {
                free(data_buf);
                free(out_buf);
                return send_status(STATUS_BAD_INPUT);
        }

        int k_span = compute_k_span(data_slots, k);
        int m_span = k_span + MAX_PARITY;
        uint8_t *full_mat = malloc((size_t)m_span * (size_t)k_span);
        uint8_t *enc_mat = malloc((size_t)p * (size_t)k);
        /* malloc guarantees alignment >= alignof(unsigned long long) for ec_base.c */
        uint8_t *g_tbls = malloc((size_t)p * (size_t)k * 32u);
        uint8_t *data_ptrs[MAX_DATA_DISKS];
        uint8_t *out_ptrs[MAX_PARITY];

        if (!full_mat || !enc_mat || !g_tbls) {
                free(full_mat);
                free(enc_mat);
                free(g_tbls);
                free(data_buf);
                free(out_buf);
                (void)send_status(STATUS_OOM);
                return false;
        }

        /*
         * Generate upstream ISA-L Reed-Solomon matrix over 0..=max_slot:
         *   rows 0..k_span-1: identity (data disks)
         *   row  k_span + 0:  P (coeff 1)
         *   row  k_span + 1:  Q (coeff 2^s)
         *   row  k_span + 2:  R (coeff 4^s)
         *
         * Note: ec_base.c uses `int` indices, so k_span = 255, m_span = 258
         * runs cleanly without uint8_t wraparound.
         */
        gf_gen_rs_matrix(full_mat, m_span, k_span);

        for (int r = 0; r < p; r++) {
                int src_row = k_span + (int)parity_kinds[r];
                for (int c = 0; c < k; c++) {
                        enc_mat[r * k + c] = full_mat[src_row * k_span + (int)data_slots[c]];
                }
                out_ptrs[r] = out_buf + (size_t)r * shard_len;
        }

        for (int c = 0; c < k; c++)
                data_ptrs[c] = data_buf + (size_t)c * shard_len;

        ec_init_tables_base(k, p, enc_mat, g_tbls);
        ec_encode_data_base((int)len, k, p, g_tbls, data_ptrs, out_ptrs);

        uint8_t status = STATUS_OK;
        bool ok = write_exact(&status, 1) && write_exact(out_buf, out_total) && fflush(stdout) == 0;

        free(full_mat);
        free(enc_mat);
        free(g_tbls);
        free(data_buf);
        free(out_buf);
        return ok;
}

static bool
handle_reconstruct(void)
{
        uint8_t num_data = 0;
        uint8_t data_slots[MAX_DATA_DISKS];
        uint8_t num_parity = 0;
        uint8_t parity_kinds[MAX_PARITY];
        uint32_t len = 0;
        bool valid = false;

        if (!read_topology(&num_data, data_slots, &num_parity, parity_kinds, &len, &valid)) {
                (void)send_status(STATUS_BAD_INPUT);
                return false;
        }

        uint8_t num_present_u8 = 0;
        if (!read_u8(&num_present_u8))
                return false;
        int k = (int)num_data;
        int p = (int)num_parity;
        int num_present = (int)num_present_u8;
        if (num_present < k || num_present > k + p) {
                (void)send_status(STATUS_BAD_INPUT);
                return false;
        }

        shard_id_t present_ids[MAX_DATA_DISKS + MAX_PARITY];
        bool seen_present_data[256] = {false};
        bool seen_present_parity[MAX_PARITY] = {false};
        for (int i = 0; i < num_present; i++) {
                if (!read_u8(&present_ids[i].tag) || !read_u8(&present_ids[i].id))
                        return false;
                if (present_ids[i].tag == TAG_DATA) {
                        if (find_data_index(data_slots, k, present_ids[i].id) < 0 ||
                            seen_present_data[present_ids[i].id]) {
                                valid = false;
                        } else {
                                seen_present_data[present_ids[i].id] = true;
                        }
                } else if (present_ids[i].tag == TAG_PARITY) {
                        if (present_ids[i].id >= MAX_PARITY ||
                            !has_parity_kind(parity_kinds, p, present_ids[i].id) ||
                            seen_present_parity[present_ids[i].id]) {
                                valid = false;
                        } else {
                                seen_present_parity[present_ids[i].id] = true;
                        }
                } else {
                        valid = false;
                }
        }

        size_t shard_len = (size_t)len;
        size_t present_total = (size_t)num_present * shard_len;
        uint8_t *present_buf = malloc(present_total);
        if (!present_buf) {
                (void)send_status(STATUS_OOM);
                return false;
        }
        if (!read_exact(present_buf, present_total)) {
                free(present_buf);
                return false;
        }

        uint8_t num_missing_u8 = 0;
        if (!read_u8(&num_missing_u8)) {
                free(present_buf);
                return false;
        }
        int num_missing = (int)num_missing_u8;
        if (num_missing > p) {
                free(present_buf);
                (void)send_status(STATUS_BAD_INPUT);
                return false;
        }

        shard_id_t missing_ids[MAX_PARITY];
        bool seen_missing_data[256] = {false};
        bool seen_missing_parity[MAX_PARITY] = {false};
        for (int i = 0; i < num_missing; i++) {
                if (!read_u8(&missing_ids[i].tag) || !read_u8(&missing_ids[i].id)) {
                        free(present_buf);
                        return false;
                }
                if (missing_ids[i].tag == TAG_DATA) {
                        if (find_data_index(data_slots, k, missing_ids[i].id) < 0 ||
                            seen_present_data[missing_ids[i].id] ||
                            seen_missing_data[missing_ids[i].id]) {
                                valid = false;
                        } else {
                                seen_missing_data[missing_ids[i].id] = true;
                        }
                } else if (missing_ids[i].tag == TAG_PARITY) {
                        if (missing_ids[i].id >= MAX_PARITY ||
                            !has_parity_kind(parity_kinds, p, missing_ids[i].id) ||
                            seen_present_parity[missing_ids[i].id] ||
                            seen_missing_parity[missing_ids[i].id]) {
                                valid = false;
                        } else {
                                seen_missing_parity[missing_ids[i].id] = true;
                        }
                } else {
                        valid = false;
                }
        }

        if (!valid) {
                free(present_buf);
                return send_status(STATUS_BAD_INPUT);
        }

        if (num_missing == 0) {
                free(present_buf);
                return send_status(STATUS_OK);
        }

        size_t out_total = (size_t)num_missing * shard_len;
        uint8_t *out_buf = malloc(out_total);
        int k_span = compute_k_span(data_slots, k);
        int m_span = k_span + MAX_PARITY;
        uint8_t *full_mat = malloc((size_t)m_span * (size_t)k_span);
        uint8_t *decode_in = malloc((size_t)k * (size_t)k);
        uint8_t *decode_inv = malloc((size_t)k * (size_t)k);
        uint8_t *rec_mat = malloc((size_t)num_missing * (size_t)k);
        uint8_t *g_tbls = malloc((size_t)num_missing * (size_t)k * 32u);
        uint8_t *sel_ptrs[MAX_DATA_DISKS];
        uint8_t *out_ptrs[MAX_PARITY];

        if (!out_buf || !full_mat || !decode_in || !decode_inv || !rec_mat || !g_tbls) {
                free(out_buf);
                free(full_mat);
                free(decode_in);
                free(decode_inv);
                free(rec_mat);
                free(g_tbls);
                free(present_buf);
                (void)send_status(STATUS_OOM);
                return false;
        }

        gf_gen_rs_matrix(full_mat, m_span, k_span);

        /* Use the first k surviving shards to form the k x k decoding matrix. */
        for (int r = 0; r < k; r++) {
                shard_id_t sid = present_ids[r];
                int full_row = (sid.tag == TAG_DATA) ? (int)sid.id : (k_span + (int)sid.id);
                for (int c = 0; c < k; c++) {
                        decode_in[r * k + c] = full_mat[full_row * k_span + (int)data_slots[c]];
                }
                sel_ptrs[r] = present_buf + (size_t)r * shard_len;
        }

        if (gf_invert_matrix(decode_in, decode_inv, k) != 0) {
                free(out_buf);
                free(full_mat);
                free(decode_in);
                free(decode_inv);
                free(rec_mat);
                free(g_tbls);
                free(present_buf);
                return send_status(STATUS_SINGULAR);
        }

        /*
         * Build recovery rows expressing each missing shard directly in terms
         * of the k chosen surviving shards:
         *   missing data slot c:  row c of decode_inv
         *   missing parity q:     parity_row(q) * decode_inv
         */
        for (int m = 0; m < num_missing; m++) {
                shard_id_t sid = missing_ids[m];
                if (sid.tag == TAG_DATA) {
                        int data_idx = find_data_index(data_slots, k, sid.id);
                        memcpy(rec_mat + (size_t)m * (size_t)k,
                               decode_inv + (size_t)data_idx * (size_t)k, (size_t)k);
                } else {
                        int p_row = k_span + (int)sid.id;
                        for (int col = 0; col < k; col++) {
                                uint8_t acc = 0;
                                for (int inner = 0; inner < k; inner++) {
                                        uint8_t coef =
                                            full_mat[p_row * k_span + (int)data_slots[inner]];
                                        acc ^= gf_mul(coef, decode_inv[inner * k + col]);
                                }
                                rec_mat[m * k + col] = acc;
                        }
                }
                out_ptrs[m] = out_buf + (size_t)m * shard_len;
        }

        ec_init_tables_base(k, num_missing, rec_mat, g_tbls);
        ec_encode_data_base((int)len, k, num_missing, g_tbls, sel_ptrs, out_ptrs);

        uint8_t status = STATUS_OK;
        bool ok = write_exact(&status, 1) && write_exact(out_buf, out_total) && fflush(stdout) == 0;

        free(out_buf);
        free(full_mat);
        free(decode_in);
        free(decode_inv);
        free(rec_mat);
        free(g_tbls);
        free(present_buf);
        return ok;
}

int
main(void)
{
        for (;;) {
                uint8_t op = 0;
                int ch = fgetc(stdin);
                if (ch == EOF)
                        break;
                op = (uint8_t)ch;

                bool ok = false;
                switch (op) {
                case OP_ENCODE:
                        ok = handle_encode();
                        break;
                case OP_RECONSTRUCT:
                        ok = handle_reconstruct();
                        break;
                default:
                        (void)send_status(STATUS_UNKNOWN_OP);
                        return 1;
                }
                if (!ok)
                        return 1;
        }
        return 0;
}
