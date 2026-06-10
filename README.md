# Universal SSD 3D Optimization Framework (通用 SSD 3D 生成实验框架)

这是一个基于 Symbiotic Score Distillation (SSD) 的通用 3D 资产生成框架。本项目结合了 **Stable Diffusion 2.1**、**LoRA (PEFT)** 和 **3D Gaussian Splatting (gsplat)**，通过引入“动态视角语义隔离 (Dynamic Semantic Isolation)”和“黄金分割点训练策略”，一举解决了传统 Text-to-3D 生成中臭名昭著的 **多面神伪影 (Janus Problem / Multi-face Artifacts)**，并能生成极具高频细节的 3D 模型。

本项目为【实验一】的完整代码实现与复现指南。

---

## ✨ 核心特性 (Key Features)

1. **彻底解决 Janus 伪影**：引入专门的 `--back_prompt` 参数，在特定视角强制进行语义隔离（如强行描述“后脑勺”、“平整的木板”），从根源上切断底层 2D 扩散模型的错误先验。
2. **黄金分割点物理参数**：经过大量消融实验，确立了 `2e-4` 的最佳 LoRA 学习率与 `800` 步的缓冲启动时机，在强力纠偏（防止多余结构）与几何体稳定（防止梯度爆炸/模式崩溃）之间取得了完美平衡。
3. **极简的通用命令行接口**：万物皆可单面生成，无需修改底层代码即可动态生成任意 3D 物体。
4. **安全防爆的导出机制**：内置几何异常点、NaN 值与飞点过滤，确保导出的 `.ply` 文件可以直接导入各类标准 3D 渲染器（如 SuperSplat）。

---

## 🛠️ 环境搭建与依赖安装 (Environment Setup)

推荐使用 Linux (Ubuntu) 操作系统及 NVIDIA 显卡 (显存 >= 16GB) 进行实验。

### 1. 创建 Conda 虚拟环境
```bash
conda create -n ssd3d python=3.10 -y
conda activate ssd3d
```

### 2. 安装 PyTorch 体系
请根据你的 CUDA 版本选择合适的 PyTorch 版本（此处以 CUDA 11.8/12.1 为例）：
```bash
# 推荐安装 PyTorch 2.0 或以上版本
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
```

### 3. 安装核心依赖包
```bash
# 安装 Diffusers, PEFT 及其他基础工具
pip install diffusers transformers accelerate peft
pip install tqdm numpy Pillow plyfile

# 安装评估指标库 (CLIP, LPIPS)
pip install open_clip_torch torchmetrics

# 安装 3D Gaussian Splatting 核心库 (需确保系统已安装 gcc/g++ 和 CUDA Toolkit)
pip install gsplat
```

---

## 📥 模型权重准备 (Model Preparation)

本实验代码默认处于**离线模式**（`os.environ["HF_HUB_OFFLINE"] = "1"`），旨在加快启动速度并适应没有外网的计算节点。

**你需要提前下载 Stable Diffusion 2.1 Base 的权重：**
1. 前往 HuggingFace 下载 [stabilityai/stable-diffusion-2-1-base](https://huggingface.co/stabilityai/stable-diffusion-2-1-base)。
2. 将模型权重保存到你的服务器本地路径中。
3. **⚠️ 重要修改：** 打开 `run_universal_ssd.py`，找到第 118 行 `AdaptivePrior` 类的初始化位置：
   ```python
   # 将 "/home/liwei/myshare/sd-2-1-base" 替换为你自己的实际本地模型路径！
   self.pipe = StableDiffusionPipeline.from_pretrained("你的/本地/路径/sd-2-1-base", torch_dtype=torch.float16).to("cuda")
   ```

---

## 🚀 运行实验 (Running Experiments)

使用 `run_universal_ssd.py` 脚本，你可以通过传入不同的 Prompt 进行消融实验和模型生成。

### 场景一：生成极易出现 Janus 伪影的非对称物体（如帝王头像）
利用 `--back_prompt` 强行覆盖背面的语义特征（如黑发、发髻），斩断双面脸：
```bash
python run_universal_ssd.py \
    --prompt "a highly detailed 3D model of a majestic Chinese emperor head sculpture, unreal engine 5, solid geometry" \
    --back_prompt "the back of a head, detailed black hair, hair bun, blank back, no face" \
    --obj_name "emperor"
```

### 场景二：生成容易出现结构冗余的物体（如只想要正面有锁的宝箱）
利用 `--back_prompt` 强调背面的平滑质感，砍掉多余的锁扣：
```bash
python run_universal_ssd.py \
    --prompt "a highly detailed 3D model of a wooden treasure chest, unreal engine 5, solid geometry" \
    --back_prompt "flat wooden planks, solid wood back, no lock, smooth surface" \
    --obj_name "chest"
```

### 场景三：生成基础 3D 物体（无需强语义隔离）
不传 `--back_prompt` 参数，框架会自动优雅退化为基础的全视角生成模式：
```bash
python run_universal_ssd.py \
    --prompt "a highly detailed 3D model of a fresh red apple, unreal engine 5, solid geometry" \
    --obj_name "apple"
```

---

## 📊 实验结果与可视化 (Results & Visualization)

实验运行完成（约需 40-50 分钟，视 GPU 性能而定）后，会在当前目录下生成以下内容：

1. **终端评估报告**：自动输出基于 CLIP Score 的文本-3D对齐度，以及 LPIPS 多视角一致性评估指标。
2. **3D 资产文件**：名为 `output_SSD_<Obj_Name>_Safe.ply` 的 3D Gaussian 点云文件。

**如何查看 `.ply` 文件？**
推荐使用在线版的 3D GS 渲染器查看你的生成结果：
* 拖入 [SuperSplat](https://playcanvas.com/supersplat/editor) 或其他兼容 3D Gaussian Splatting 的 WebGL 浏览器即可进行 360 度交互式预览。

---

## 📝 引用 (Citation)
如果您在研究中使用了本框架或借鉴了“动态语义隔离”防止 Janus 伪影的思路，请引用我们的论文（实验一）。
