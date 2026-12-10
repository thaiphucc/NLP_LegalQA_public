# Pilot evidence snapshot — provenance and limits

`corpus.json` is the only authoritative input for the bounded LegalQA pilot. This README records how its rows were source-checked; it is **not** legal authority and does not replace the cited official documents.

## Review status

- `snapshot_id`: `vn-motorcycle-pilot-2024-12-01_2025-01-31-v1`
- `reviewed_on`: `2026-12-10`
- Reviewer: project maintainer, working from the official attachments listed below.
- This is **maintainer source-review**, not independent legal review, not expert validation, and not a finding that any provision is currently in force nationwide. No independent Vietnamese legal reviewer has checked these rows.
- The snapshot bounds a demo window only: `2024-12-01` through `2025-01-31` inclusive. The half-open version intervals are `[2024-12-01, 2025-01-01)` and `[2025-01-01, 2025-02-01)`. They are not claims about the instruments' entire validity.

## Scope

The corpus covers a one-off, completed, ordinary motorcycle incident on a public road in Vietnam involving an adult rider, no collision, and no competing directions or special circumstances. Answers derived from it are base fine ranges only; licence sanctions, appeals, compound offences and what would actually be imposed are out of scope.

Ongoing conduct is **not** answered by the completed-incident date rule. Article 54(2) of Decree 168/2024/NĐ-CP applies the instrument in force when the violation is discovered to conduct still being performed; that rule is recorded as transition evidence but is not implemented as an answer path.

The `wrong_lane` conduct quote is broader than the supported facts (it also mentions opposing lanes, fixed dividers and sidewalks). The shared evidence gate must exclude unsupported profiles; a matching quote is not a determination that a case is in scope.

## Official attachments and reuse

| Document | Official source | Attachment SHA-256 |
| --- | --- | --- |
| 100/2019/NĐ-CP | [Công báo landing page](https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-100-2019-nd-cp-30341/29265.htm) (links the official Công báo số 21+22 PDF used for the quotes) | `a7449b82cd0092d5dd9ade6634cdfb3639957cb981e8f2e147d810877236ad83` |
| 123/2021/NĐ-CP | [signed attachment](https://datafiles.chinhphu.vn/cpp/files/vbpq/2022/01/nd-123_2021-12-28-1-.signed.pdf) | `664e5d08755e92107886767c5ccd0345b89d5a31b05cb923c2fa123bf1198f4e` |
| 168/2024/NĐ-CP | [signed attachment](https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf) | `7bb11b939d162499ab404aa41a940cce05dbf071d9cbae7a8898b00d4b4a48bd` |

The 100/2019 attachment is the official PDF linked by the Công báo landing page (Công báo số 21+22, published 2020-01-08). The Gazette footer states the reuse condition: **“Ghi rõ nguồn 'congbao.chinhphu.vn' khi phát hành lại thông tin từ các nguồn này.”** Any republication of the Công báo excerpts must attribute `congbao.chinhphu.vn`.

The government's [searchable 168/2024 text](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-dinh-168-2024-nd-cp-quy-dinh-xu-phat-vi-pham-hanh-chinh-ve-trat-tu-atgt-duong-bo-119241231164556785.htm) was used only as a navigation aid; the signed attachment remains the authority for its rows.

## Locator convention

- Locators give the printed provision coordinates first, then the source page.
- For 100/2019, `trang in` is the Công báo printed page and `PDF trang` is the 1-based page index in the 21+22 attachment (printed page = PDF index + 1). Example: `Điều 6 khoản 4 điểm e; Công báo số 21+22, trang in 23 (PDF trang 22)`.
- For 123/2021 and 168/2024, `trang in` is the printed page number in the signed PDF, which coincides with the 1-based PDF page index.
- The 168/2024 attachment is a scan without a usable text layer. Its page coordinates rest on the maintainer's visual review of rendered page images; its exact quote text was separately cross-checked against the government's searchable 168/2024 text. The 100/2019 and 123/2021 attachments have text layers; their quotes were checked against those layers and the printed page coordinates were confirmed from the page images.

## Row notes

- `rider_helmet@2024-12-01` cites the base amount clause in 100/2019 Article 6(3), the inserted point `n` added by 123/2021 Article 2(4)(b), and the row-level repeal excerpt from 123/2021 Article 2(36)(b). The repeal quote is deliberately limited to the unambiguous contiguous text `b) Bãi bỏ điểm i, điểm k khoản 2;`; the final point letter on signed page 83 is visually ambiguous and was not used.
- Top-level transition evidence from 168/2024 covers the repeal coordinate (Article 52(8)(d)), commencement (Article 53(1)–(2)) and the completed-versus-ongoing transition rule (Article 54(1)–(2)). The repeal citation is the contiguous point excerpt `d) Bãi bỏ Điều 5, Điều 6, Điều 7, Điều 8, Điều 9, Điều 10, Điều 11;`; the Article 52(8) heading is not joined into that quote.
- Every answered result in either epoch returns its version's evidence **plus** all top-level transition evidence, so the UI can group transition sources separately. This is a return-contract decision, not a claim that the repeal applies retroactively or a legal-validity finding.
- Every quote is an exact contiguous excerpt; no synthetic annotation is stored in a quote. Fictional or third-party fixture text is not part of this snapshot.

## Out of coverage

Dates before `2024-12-01` and after `2025-01-31`, including the period of Decree 238/2026, are outside the pilot. Retrieval time, document-level status labels and model output are not used to infer validity.