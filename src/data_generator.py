import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# --- Part 1: 定义生成单个“指纹”的核心函数 ---

def generate_daily_load(base_load, status):
    """
    生成单日的24小时负荷曲线（一个“指纹”）

    Args:
        base_load (float): 基础负荷，代表夜间最低水平
        status (str): 运行状态 ('weekday', 'weekend', 'exam_week', 'holiday')

    Returns:
        numpy.ndarray: 包含24个数据点的负荷曲线
    """
    hours = np.arange(24)
    load_curve = np.zeros(24)

    # A. 搭建骨架：使用高斯函数（钟形曲线）模拟一天中的用电高峰
    def gaussian(x, mu, sigma, amplitude):
        return amplitude * np.exp(- (x - mu) ** 2 / (2 * sigma ** 2))

    # B. 塑造特征：根据不同状态，调整高峰的位置、高度和宽度
    if status == 'weekday':
        # 工作日：上午和下午有两个高峰，中午有休息低谷
        morning_peak = gaussian(hours, mu=9.5, sigma=1.5, amplitude=40)
        afternoon_peak = gaussian(hours, mu=15.0, sigma=2.0, amplitude=50)
        load_curve = morning_peak + afternoon_peak

    elif status == 'weekend':
        # 周末：白天有一个平缓、较低的高峰
        day_peak = gaussian(hours, mu=14.0, sigma=4.0, amplitude=35)
        load_curve = day_peak

    elif status == 'exam_week':
        # 考试周：类似工作日，但晚上自习导致第二个高峰更高、更长
        morning_peak = gaussian(hours, mu=9.0, sigma=1.5, amplitude=45)
        evening_peak = gaussian(hours, mu=19.0, sigma=3.5, amplitude=65)  # 晚高峰
        load_curve = morning_peak + evening_peak

    elif status == 'holiday':
        # 节假日：几乎没有高峰，只有非常低的基础负荷
        load_curve = np.zeros(24)

    # C. 增加噪声：让曲线更真实
    #    - `base_load`: 叠加基础负- 荷
    #    - `noise`: 叠加随机噪声
    noise_level = np.random.uniform(0.03, 0.08)  # 3% to 8% 的随机噪声
    noise = np.random.normal(0, (base_load + load_curve).mean() * noise_level, 24)
    final_load = base_load + load_curve + noise

    # 确保负荷不会是负数
    return np.maximum(0, final_load)


# --- Part 2: 批量生成数据并保存 ---

# 设置参数
n_samples_per_status = 250  # 每种状态生成250条样本
base_load_level = 15  # 基础负荷值 (kW)
statuses = ['weekday', 'weekend', 'exam_week', 'holiday']

all_data = []
for status in statuses:
    for _ in range(n_samples_per_status):
        # 让基础负荷也有一点随机性
        random_base = base_load_level + np.random.normal(0, 2)
        daily_load = generate_daily_load(random_base, status)

        # 将数据和标签组合起来
        row = np.append(daily_load, status)
        all_data.append(row)

# 创建DataFrame
columns = [f'hour_{i}' for i in range(24)] + ['status']
df = pd.DataFrame(all_data, columns=columns)

# 保存到CSV文件
os.makedirs('data', exist_ok=True)
df.to_csv('data/synthetic_load_data.csv', index=False) # 整理到 .py 脚本时使用此路径
print("数据生成完毕!")
print(df.head())

# --- Part 3: 可视化检查 ---
hour_columns = [f'hour_{i}' for i in range(24)]
df[hour_columns] = df[hour_columns].astype(float)

# 绘制每种状态的一个样本，检查“指纹”是否符合预期
print("\nData types after conversion:")
print(df.dtypes)  # 检查一下数据类型是否已变为float64

plt.figure(figsize=(12, 8))
for status in statuses:
    # 这里的 .iloc[0] 是为了只取每种类型的第一个样本来画图，让图形更清晰
    sample_row = df[df['status'] == status].iloc[0]

    # sample_row[:-1] 选取了从第一列到倒数第二列的所有小时数据
    plt.plot(range(24), sample_row[:-1], label=status, alpha=0.8, marker='o', markersize=4)

plt.title('Sample of Generated "Power Fingerprints" (Corrected)')
plt.xlabel('Hour of Day')
plt.ylabel('Power Load (kW)')
plt.xticks(range(0, 25, 2))
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.show()