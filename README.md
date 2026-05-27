# AI Infra Learning

学习路线：AI 人工智能基础设施系统化学习记录

## 阶段一：入门筑基

### Task 1-2：GPU 监控脚本
- 文件：`gpu_monitor.sh`
- 功能：每隔指定秒数采集 GPU 利用率、显存、温度、功耗，写入 CSV 日志
- 技术点：nvidia-smi、Shell 脚本、日志轮换、告警机制

### Task 1-3：CUDA Kernel 向量加法
- 文件：`vector_add.cu`
- 功能：GPU 并行向量加法，与 CPU 版本对比耗时
- 结果：矩阵乘法 GPU 加速 173x，向量加法 GPU 反而慢（算术强度低）

### Task 1-4：PyTorch MNIST 训练
- 文件：`mnist_train.py`
- 功能：CNN 训练手写数字识别
- 结果：测试集准确率 99.14%

### Task 1-5：GPU 趋势图
- 技术点：nvidia-smi dmon、pandas、matplotlib
