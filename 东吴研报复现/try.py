import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# 参数配置
data_path = "/Users/zhangshuhao/Desktop/quant/cleaned_data"
start_date = '2014-01-01'
end_date = '2023-12-31'
lookback = 20  # 回看20个交易日
quantiles = 5   # 分为5组

# 预处理函数：计算隔夜收益率和昨日换手率
def preprocess_stock_data(file_path):
    df = pd.read_csv(file_path)
    df['TRADE_DATE'] = pd.to_datetime(df['TRADE_DATE'])
    df = df.sort_values('TRADE_DATE').reset_index(drop=True)

    # 计算隔夜收益率（使用原始价格）
    df['overnight_ret'] = df['OPEN_PRICE'] / df['PRE_CLOSE_PRICE'] - 1

    # 计算昨日换手率（用当日的TURNOVER_RATE作为昨日换手率）
    df['prev_turnover'] = df['TURNOVER_RATE'].shift(1)

    # 过滤停牌及无效数据
    df = df[df['is_paused'] == 0]  # 停牌日数据排除
    df = df[df['overnight_ret'].notna() & df['prev_turnover'].notna()]

    return df[['TICKER_SYMBOL', 'TRADE_DATE', 'overnight_ret', 'prev_turnover']]

# 读取并合并全量数据
all_data = []
for file in tqdm(os.listdir(data_path)):
    if file.endswith('.csv'):
        file_path = os.path.join(data_path, file)
        stock_df = preprocess_stock_data(file_path)
        all_data.append(stock_df)

merged_df = pd.concat(all_data).sort_values(['TRADE_DATE', 'TICKER_SYMBOL'])

# 生成月末截面日期序列
dates = pd.date_range(start=start_date, end=end_date, freq='ME')
month_ends = merged_df.groupby(pd.Grouper(key='TRADE_DATE', freq='ME')).max().index

# 主计算逻辑
results = []
for month_end in tqdm(month_ends):
    # 获取当前月份所有股票数据
    month_data = merged_df[merged_df['TRADE_DATE'] <= month_end]

    # 对每个股票计算过去lookback日的隔夜收益和换手率
    def calculate_factors(group):
        # 取最近lookback个交易日
        subset = group.tail(lookback)
        if len(subset) < lookback:
            return None

        # 按昨日换手率排序
        sorted_subset = subset.sort_values('prev_turnover')

        # 分5组计算各组的平均隔夜收益
        split_indices = np.array_split(sorted_subset.index, quantiles)
        factors = []
        for i in range(quantiles):
            factors.append(sorted_subset.loc[split_indices[i], 'overnight_ret'].mean())

        return pd.Series({
            'factor1': factors[0],
            'factor5': factors[-1],
            'last_date': month_end
        })

    # 应用计算
    stock_factors = month_data.groupby('TICKER_SYMBOL').apply(calculate_factors).dropna()

    # 截面标准化
    stock_factors['factor1_z'] = (stock_factors['factor1'] - stock_factors['factor1'].mean()) / stock_factors['factor1'].std()
    stock_factors['factor5_z'] = (stock_factors['factor5'] - stock_factors['factor5'].mean()) / stock_factors['factor5'].std()

    # 合成新隔夜因子
    stock_factors['new_overnight_factor'] = stock_factors['factor1_z'] - stock_factors['factor5_z']

    results.append(stock_factors[['last_date', 'factor1', 'factor5', 'factor1_z', 'factor5_z', 'new_overnight_factor']])

# 合并最终结果
final_factor = pd.concat(results)
print(final_factor.head())

# 保存结果
final_factor.to_csv('new_overnight_factor.csv', index=True)    