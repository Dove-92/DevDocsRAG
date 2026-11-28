# SPDX-License-Identifier: Apache-2.0
# Contains code derived from Langchain-Chatchat v0.2.10 (project contributors).
# Upstream: https://github.com/chatchat-space/Langchain-Chatchat/blob/v0.2.10/document_loaders/ocr.py
# License copy: licenses/Langchain-Chatchat-v0.2.10-Apache-2.0.txt (repository root).
# Modified version: Simplified imports, annotations and direct returns; retained OCR backend selection.
# Attribution/change notice added 2026-11-28; listed differences predate this notice.
# Upstream-derived code is not relicensed by the root MIT LICENSE.

"""按可用依赖选择 RapidOCR 推理后端。"""

def get_ocr(use_cuda: bool = True):
    try:
        from rapidocr_paddle import RapidOCR
        return RapidOCR(det_use_cuda=use_cuda, cls_use_cuda=use_cuda, rec_use_cuda=use_cuda)
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
