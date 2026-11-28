# 第三方声明

根目录 [MIT License](LICENSE) 仅适用于本项目有权授权的原创贡献。以下第三方代码、文档、模型和依赖保留各自许可，不由根许可证重新授权。

## 文档加载与切分代码

以下文件包含源自 [Langchain-Chatchat v0.2.10](https://github.com/chatchat-space/Langchain-Chatchat/tree/v0.2.10) 及其贡献者的 Apache-2.0 代码：

| 本项目路径 | 上游路径 |
| --- | --- |
| rag_qa/document_loaders/docx_loader.py | document_loaders/mydocloader.py |
| rag_qa/document_loaders/pdf_loader.py | document_loaders/mypdfloader.py |
| rag_qa/document_loaders/presentation_loader.py | document_loaders/mypptloader.py |
| rag_qa/document_loaders/image_loader.py | document_loaders/myimgloader.py |
| rag_qa/document_loaders/ocr.py | document_loaders/ocr.py |
| rag_qa/text_splitters/chinese_recursive.py | text_splitter/chinese_recursive_text_splitter.py |

[Apache-2.0 许可证副本](licenses/Langchain-Chatchat-v0.2.10-Apache-2.0.txt) 随源码保留。各文件顶部保留来源及修改声明，说明加载接口、命名、OCR 入口、导入和演示代码等差异；分发时应一并保留这些声明。

## 文档语料

| 目录 | 来源、版权与许可 |
| --- | --- |
| rag_qa/data/langchain_data/ | [LangChain 文档](https://github.com/langchain-ai/docs)，Copyright (c) 2025 LangChain；[MIT 副本](licenses/langchain-docs-MIT.txt) |
| rag_qa/data/transformers_data/ | [Transformers 文档](https://github.com/huggingface/transformers/tree/main/docs)，Copyright 2018- The Hugging Face team；[Apache-2.0 副本](licenses/transformers-Apache-2.0.txt) |

保留语料和图片中的原有声明。现有文件的精确上游快照及逐文件来源仍待确认，不将上述根许可证视作所有内容均已获授权的证明。Milvus、BGE 文档、100 题原始评测材料与完整模型输出不随源码分发；公开评测汇总仅含聚合指标和证据哈希，合成测试夹具不含原始语料。

## 模型与外部资源

模型权重不随源码分发：

- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 和 [BAAI/bge-reranker-large](https://huggingface.co/BAAI/bge-reranker-large)：模型卡标注 MIT，本项目直接调用预训练权重；[FlagEmbedding 实现许可证](https://github.com/FlagOpen/FlagEmbedding/blob/v1.3.5/LICENSE)。
- [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)：Apache-2.0；查询分类器在该基座上监督微调。[上游许可证](https://github.com/google-research/bert/blob/master/LICENSE)。另行分发权重时须保留基座及模型的适用声明，并确认训练数据权利。
- 页面通过 CDN 加载 [Font Awesome Free 6.4.0](https://github.com/FortAwesome/Font-Awesome/blob/6.4.0/LICENSE.txt)（Fonticons, Inc.；代码 MIT、字体 OFL-1.1、图标 CC-BY-4.0）及 [Marked](https://github.com/markedjs/marked/blob/master/LICENSE.md)（MIT；当前 CDN 地址未固定版本）。资源的原有版权与许可应保留。
- requirements.txt 中的库由包管理器另行安装，适用各自许可；本仓库不附这些库的实现或二进制。另行分发依赖包、镜像或安装程序时，需保留实际包及捆绑组件要求的许可证和声明。生成模型/API 服务另受实际供应商条款约束。

## PyMuPDF 许可边界

PDF 加载器直接使用 PyMuPDF 1.23.16，其 [版本声明](https://pypi.org/project/PyMuPDF/1.23.16/) 与 [官方许可说明](https://pymupdf.io/licensing) 为 AGPLv3／商业双许可。根 MIT 和本 NOTICE 均不能替代其义务。

目前尚未选择许可路线。保留该依赖时，需确认实际组合与分发范围：选择 AGPL 路线须满足覆盖作品的许可、版权、修改声明、完整对应源码及适用的网络源码提供义务；商业路线需取得覆盖实际使用方式的授权。替换依赖须另行实施并验证 PDF 能力。本次未改变根许可证、接受 AGPL、购买授权或替换功能。
