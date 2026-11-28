# SPDX-License-Identifier: Apache-2.0
# Contains code derived from Langchain-Chatchat v0.2.10 (project contributors).
# Upstream: https://github.com/chatchat-space/Langchain-Chatchat/blob/v0.2.10/document_loaders/myimgloader.py
# License copy: licenses/Langchain-Chatchat-v0.2.10-Apache-2.0.txt (repository root).
# Modified version: Adapted to BaseLoader/Document; renamed module/class; removed demos.
# Attribution/change notice added 2026-11-28; listed differences predate this notice.
# Upstream-derived code is not relicensed by the root MIT LICENSE.

from typing import Iterator
from rag_qa.document_loaders.ocr import get_ocr
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader


class ImageLoader(BaseLoader):
    """通过 OCR 提取图片文字。"""

    def __init__(self, img_path: str) -> None:
        """Initialize the loader with a file path.

        Args:
            img_path: The path to the img to load.
        """
        self.img_path = img_path

    def lazy_load(self) -> Iterator[Document]:
        """解析文件并逐项返回文档。"""

        line = self.img2text()
        yield Document(page_content=line, metadata={"source": self.img_path})

    def img2text(self):
        resp = ""
        ocr = get_ocr()
        result, _ = ocr(self.img_path)
        if result:
            ocr_result = [line[1] for line in result]
            resp += "\n".join(ocr_result)
        return resp
