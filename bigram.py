# 导入PyTorch深度学习框架
import torch
# 导入PyTorch的神经网络模块
import torch.nn as nn
# 从PyTorch的nn模块导入functional模块并简写为F，方便使用其中的函数（如softmax、cross_entropy等）
from torch.nn import functional as F

# 超参数设置
# 批量大小：每次训练时并行处理的独立序列数量
batch_size = 32  # how many independent sequences will we process in parallel?
# 块大小：用于预测的最大上下文长度（每个序列包含的字符数）
block_size = 8  # what is the maximum context length for predictions?
# 最大迭代次数：训练过程的总迭代次数
max_iters = 3000
# 评估间隔：每隔多少个迭代步骤评估一次模型性能
eval_interval = 300
# 学习率：控制模型参数更新的步长大小
learning_rate = 1e-2
# 设备选择：优先使用GPU（cuda）进行加速，如果没有则使用CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# 评估迭代次数：每次评估模型时使用的迭代次数
eval_iters = 200
# ------------

# 设置随机种子，确保实验结果可复现
torch.manual_seed(1337)

# 读取训练数据文件（莎士比亚文本数据集）
# 可以通过以下命令下载：wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 获取文本中所有唯一字符，并按字母顺序排序
chars = sorted(list(set(text)))
# 计算词汇表大小（唯一字符的数量）
vocab_size = len(chars)
# 创建字符到整数的映射字典（字符编码）
stoi = { ch:i for i,ch in enumerate(chars) }
# 创建整数到字符的映射字典（字符解码）
itos = { i:ch for i,ch in enumerate(chars) }
# 定义编码函数：将字符串转换为整数列表
encode = lambda s: [stoi[c] for c in s]  # encoder: take a string, output a list of integers
# 定义解码函数：将整数列表转换为字符串
decode = lambda l: ''.join([itos[i] for i in l])  # decoder: take a list of integers, output a string

# 将文本数据拆分为训练集和验证集
# 将整个文本编码为整数张量
data = torch.tensor(encode(text), dtype=torch.long)
# 计算训练集大小（总数据的90%）
n = int(0.9*len(data))  # first 90% will be train, rest val
# 训练集：前90%的数据
train_data = data[:n]
# 验证集：剩余10%的数据
val_data = data[n:]

# 数据加载函数
def get_batch(split):
    # 根据split参数选择使用训练集还是验证集
    data = train_data if split == 'train' else val_data
    # 随机生成batch_size个起始索引，确保每个索引对应的序列都不会超出数据范围
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # 创建输入张量x：将每个起始索引对应的block_size长度的序列堆叠起来
    x = torch.stack([data[i:i+block_size] for i in ix])
    # 创建目标张量y：每个序列对应的下一个字符序列（与x错开一位）
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    # 将数据转移到指定设备（GPU或CPU）
    x, y = x.to(device), y.to(device)
    return x, y

# 定义一个装饰器，用于禁用梯度计算，提高评估效率并减少内存使用
@torch.no_grad()
def estimate_loss():
    # 创建一个字典用于存储训练集和验证集的损失
    out = {}
    # 将模型设置为评估模式（不启用dropout等训练特有的操作）
    model.eval()
    # 分别评估训练集和验证集的损失
    for split in ['train', 'val']:
        # 创建一个张量用于存储多次评估的损失值
        losses = torch.zeros(eval_iters)
        # 进行多次评估，取平均值以获得更稳定的损失估计
        for k in range(eval_iters):
            # 获取一批数据
            X, Y = get_batch(split)
            # 前向传播计算logits和损失
            logits, loss = model(X, Y)
            # 存储当前批次的损失值
            losses[k] = loss.item()
        # 计算平均损失
        out[split] = losses.mean()
    # 将模型恢复为训练模式
    model.train()
    return out

# 定义一个简单的双元语言模型类，继承自nn.Module
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        # 调用父类的初始化方法
        super().__init__()
        # 创建一个词嵌入表，形状为(vocab_size, vocab_size)
        # 该表将每个字符的索引直接映射到下一个字符的logits
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx和targets都是形状为(B, T)的整数张量，其中B是批量大小，T是序列长度
        # 通过词嵌入表获取每个字符的logits，形状变为(B, T, C)，其中C是词汇表大小
        logits = self.token_embedding_table(idx)  # (B,T,C)

        # 如果没有提供目标值，只返回logits，不计算损失
        if targets is None:
            loss = None
        else:
            # 提取批量大小(B)、序列长度(T)和词汇表大小(C)
            B, T, C = logits.shape
            # 将logits重塑为(B*T, C)，以便使用交叉熵损失函数
            logits = logits.view(B*T, C)
            # 将targets重塑为(B*T)，与logits的形状匹配
            targets = targets.view(B*T)
            # 计算交叉熵损失
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx是形状为(B, T)的当前上下文序列
        # 循环生成指定数量的新字符
        for _ in range(max_new_tokens):
            # 获取当前上下文的预测结果
            logits, loss = self(idx)    
            # 只关注最后一个时间步的预测结果，形状变为(B, C)
            logits = logits[:, -1, :]  # becomes (B, C)
            # 对logits应用softmax函数，将其转换为概率分布
            probs = F.softmax(logits, dim=-1)  # (B, C)
            # 根据概率分布采样下一个字符的索引，形状为(B, 1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # 将新采样的字符索引追加到当前上下文序列中
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        # 返回生成的完整序列
        return idx

# 创建模型实例
model = BigramLanguageModel(vocab_size)
# 将模型转移到指定设备（GPU或CPU）
m = model.to(device)

# 创建AdamW优化器，用于更新模型参数
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 训练循环
for iter in range(max_iters):
    # 每隔eval_interval个迭代步骤评估一次模型性能
    if iter % eval_interval == 0:
        # 计算训练集和验证集的损失
        losses = estimate_loss()
        # 打印当前迭代步骤和损失值
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # 获取一批训练数据
    xb, yb = get_batch('train')

    # 前向传播计算logits和损失
    logits, loss = model(xb, yb)
    # 清空之前的梯度信息
    optimizer.zero_grad(set_to_none=True)
    # 反向传播计算梯度
    loss.backward()
    # 更新模型参数
    optimizer.step()

# 使用训练好的模型生成文本
# 创建一个初始上下文：形状为(1, 1)的张量，值为0（对应词汇表中的第一个字符）
context = torch.zeros((1, 1), dtype=torch.long, device=device)
# 生成500个新字符并打印结果
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
