# 该脚本用于:基于BERT模型实现查询分类器，将用户查询分为'通用知识'和'专业咨询'两大类
# 核心流程:加载预训练BERT模型->数据预处理 > 模型训练 ->模型评估->预测查询类别
# 应用场景:在RAG系统中，可根据分类结果决定是否需要检索专业文档(例如:专业咨询可检索文档，通用知识由模型直接回复即可)


import numpy as np
if not hasattr(np.dtypes, "UInt32DType"):
    class FakeUInt32DType:
        name = "uint32"
    np.dtypes.UInt32DType = FakeUInt32DType

if not hasattr(np.dtypes, "UInt64DType"):
    class FakeUInt64DType:
        name = "uint64"
    np.dtypes.UInt64DType = FakeUInt64DType

if not hasattr(np.dtypes, "VoidDType"):
    class FakeVoidDType:
        name = "void"
    np.dtypes.VoidDType = FakeVoidDType

# 导入标准库
import os,sys

# 路径配置:解决跨目录模块导入问题 ->定位项目各层级目录.
current_dir = os.path.dirname(os.path.realpath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0,project_root)

# 导入 PyTorch
import torch
# 导入日志
from base.logger import logger

# 导入 Transformers 库         # BERT分词器和序列分类模型
from transformers import BertTokenizer, BertForSequenceClassification

from transformers import Trainer
from sklearn.metrics import classification_report, confusion_matrix

class QueryClassifier:
    def __init__(self,model_path=None):
        # 1.存储模型路径:用于后续加载或保存模型
        self.model_path = model_path or os.path.join(rag_qa_path, 'models', 'bert_query_classifier_devdocs')
        # 2.加载BERT分词器:将文本转换成模型可以理解的输入.
        # 2.1拼接预训练BERT模型的本地路径
        self.bert_path = os.path.join(rag_qa_path,'models','bert-base-chinese')
        # 2.2加载分词器.
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        # 3.初始化模型变量，后续通过Load_model()加载或创建模型.
        self.model = None
        # 4.选择模型运行设备.
        self.device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
        # 5.记录日志.
        logger.info(f'使用设备:{self.device}')
        # 6.定义标签映射:将标签映射为模型输出的索引.即:通用知识-> 0，专业咨询 ->1.
        self.label_map={"通用知识":0,"专业咨询":1}
        # 7.加载模型:初始化时，自动调用Load_model()，确保模型可用.
        self.load_model()
    """
     分词器	词表在预训练阶段已固定，微调不改变它，直接用预训练的即可
     分类器	微调改变了分类头权重，必须优先加载自己训练好的，才能做正确分类；没有才用预训练 BERT 兜底
     """
    def load_model(self):
        """
        函数功能:加载模型，优先从self.model_path加载，不存在则初始化基于 bert-base-chinese的新模型
        :return:
        """
        # 1.检查模型路径是否存在  即:是否有已训练的模型
        if os.path.exists(self.model_path):
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            logger.info(f"加载模型:{self.model_path}")
        else:
            # 2.若模型不存在，初始化新模型
            # 参1:模型路径，参2:二分类任务.
            self.model = BertForSequenceClassification.from_pretrained(self.bert_path, num_labels=2)
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录初始化模型的日志
            logger.info("初始化新 BERT 模型")

    def save_model(self):
        self.model.save_pretrained(self.model_path,safe_serialization=False)
        self.tokenizer.save_pretrained(self.model_path)
        logger.info(f"保存模型至:{self.model_path}")

    def preprocess_data(self,texts,labels):
        """
        函数功能:对文本进行分词，阶段，填充，将标签转换为:数字.
        :param texts:待处理的文本列表
        :param labels:文本对应的标签列表.
        :return:处理后的编码(input_ids,attention_mask)和 数字标签列表
        """
        # 1.文本编码:使用BERT分词器将文本转换为模型输入格式.
        encodings = self.tokenizer(
            texts,
            truncation=True,    # 超过最大长度时截断
            padding=True,       # 不足最大长度时填充
            max_length=128,     # 最大长度
            return_tensors="pt"     # 返回张量
        )
        return encodings, [self.label_map[label] for label in labels]

    def create_dataset(self,encodings,labels):
        # 1.定义内部Dataset类,继承子torch.utils.data.Dataset
        class Dataset(torch.utils.data.Dataset):
            # 2.初始化方法:接收编码和标签，创建内部Dataset类.
            def __init__(self,encodings,labels):
                super().__init__()
                self.encodings = encodings       # 文本编码,格式:(input_ids,attention_mask)
                self.labels = labels             # 数字标签列表，格式:[0，1，0，1，...]

            # 3.根据索引返回单条数据(编码 +标签)
            def __getitem__(self, idx):
                item = {key: val[idx] for key, val in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

            def __len__(self):
                return len(self.labels)

        return Dataset(encodings, labels)


    def compute_metrics(self,eval_pred):
        """
        函数功能:计算分类任务的评估指标(准确率)
        :param eval_pred:包含模型输出logits 和 真实标签的元素
        :return:准确率字典.
        """
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}

    def evaluate_model(self,texts,labels):
        """
        函数功能:在给定文本和标签上评估模型，输出分类报告和混淆矩阵.
        :param texts:待评估的文本列表
        :param labels:文本对应的真实标签(数字形式)
        """
        # 1.对文本进行编码，仅处理文本，因为标签已经转换为数字了
        encodings=self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        # 2.创建评估数据集.
        dataset = self.create_dataset(encodings, labels)

        # 3.使用Trainer进行预测.
        trainer = Trainer(model=self.model)
        predictions = trainer.predict(dataset)

        # 4.解析预测结果:取Logits最大值对应的索引作为预测结果
        pred_labels = np.argmax(predictions.predictions, axis=-1)
        true_labels = labels  # 直接使用数字标签

        # 5.记录评估结果到日志
        logger.info("分类报告:")
        logger.info(classification_report(
            true_labels,
            pred_labels,
            target_names=["通用知识", "专业咨询"]       # 指定标签名称，使报告更易读
        ))
        # 混淆矩阵:展示预测标签 和 真实标签的匹配情况.
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))

    def predict_category(self,query):
        """
        函数功能:对单个查询文本进行类别预测  通用知识或者 专业咨询
        :param query:待分类的查询文本
        :return:类别名称(文本标签)
        """
        if self.model is None:
            # 模型未加载
            logger.error("模型未训练或加载!")
            return '通用知识'

        # 2.对查询文本进行编码.
        encoding=self.tokenizer(
            query,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        # 3.将编码数据迁移到指定设备。
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        # 4.模型推理 ->不计算梯度，提高效率.
        with torch.no_grad():
            # 4.1获取模型输出 -> 包含Logits
            outputs = self.model(**encoding)
            # 4.2获取预测结果 ->获取logits最大值对应的索引作为预测结果.
            prediction = torch.argmax(outputs.logits, dim=1).item()

        # 根据预测结果返回类别
        return "专业咨询" if prediction == 1 else "通用知识"
