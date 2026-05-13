import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import glob  # 新增glob模块提高文件遍历效率

# 参数配置
data_path = "/Users/zhangshuhao/Desktop/quant/cleaned_data"
start_date = '2014-01-01'
end_date = '2023-12-31'
lookback = 20  
quantiles = 5   

# 预处理函数优化：添加dtype参数减少内存占用
def preprocess_stock_data(file_path):
    dtype = {
        'TICKER_SYMBOL': 'category',
        'OPEN_PRICE': 'float32',
        'PRE_CLOSE_PRICE': 'float32',
        'TURNOVER_RATE': 'float32',
        'is_paused': 'int8'
    }
    df = pd.read_csv(file_path, dtype=dtype)
    df['TRADE_DATE'] = pd.to_datetime(df['TRADE_DATE'])
    df = df.sort_values('TRADE_DATE').reset_index(drop=True)
    
    # 计算隔夜收益率（使用原始价格）
    df['overnight_ret'] = df['OPEN_PRICE'] / df['PRE_CLOSE_PRICE'] - 1
    
    # 计算昨日换手率（用前一日数据）
    df['prev_turnover'] = df['TURNOVER_RATE'].shift(1)
    
    # 过滤停牌及无效数据
    df = df[df['is_paused'] == 0]
    df = df.dropna(subset=['overnight_ret', 'prev_turnover'])
    
    return df[['TICKER_SYMBOL', 'TRADE_DATE', 'overnight_ret', 'prev_turnover']]

# 使用glob提高文件遍历效率
all_data = []
file_list = glob.glob(os.path.join(data_path, '*.csv'))  # 更高效的文件筛选方式
for file_path in tqdm(file_list, desc='Processing files'):
    stock_df = preprocess_stock_data(file_path)
    all_data.append(stock_df)

merged_df = pd.concat(all_data).sort_values(['TRADE_DATE', 'TICKER_SYMBOL'])

# 生成真实的月末交易日序列（避免自然月末非交易日的情况）
trade_dates = pd.to_datetime(merged_df['TRADE_DATE'].unique())
month_ends = trade_dates.to_period('M').to_timestamp('M')
month_ends = sorted(list(set(month_ends) & set(trade_dates)))  # 确保是真实交易日

# 改进后的因子计算函数：使用pd.qcut进行精确分位数分组
def calculate_factors(group):
    # 取最近lookback个交易日
    subset = group.tail(lookback)
    if len(subset) < lookback:
        return None
    
    try:
        # 使用pd.qcut进行精确分位数分组
        subset['quantile'] = pd.qcut(subset['prev_turnover'], 
                                   q=quantiles, 
                                   labels=False,
                                   duplicates='drop')
    except ValueError:
        return None
    
    # 计算各分组的平均隔夜收益
    factors = []
    for q in range(quantiles):
        q_data = subset[subset['quantile'] == q]
        if len(q_data) == 0:
            return None
        factors.append(q_data['overnight_ret'].mean())
    
    return pd.Series({
        'factor1': factors[0],
        'factor5': factors[-1],
        'last_date': month_end
    })

# 主计算逻辑优化：使用swifter加速apply运算（需安装swifter）
results = []
for month_end in tqdm(month_ends, desc='Processing months'):
    # 获取当前月份所有股票数据
    month_data = merged_df[merged_df['TRADE_DATE'] <= month_end]
    
    # 应用计算（使用更高效的分组方式）
    stock_factors = month_data.groupby('TICKER_SYMBOL', group_keys=False).apply(calculate_factors).dropna()
    
    # 截面标准化优化：使用更高效的向量化操作
    for col in ['factor1', 'factor5']:
        mean = stock_factors[col].mean()
        std = stock_factors[col].std()
        stock_factors[f'{col}_z'] = (stock_factors[col] - mean) / std
    
    # 合成新隔夜因子
    stock_factors['new_overnight_factor'] = stock_factors['factor1_z'] - stock_factors['factor5_z']
    
    results.append(stock_factors[['last_date', 'new_overnight_factor']])

# 合并最终结果时重置索引
final_factor = pd.concat(results).reset_index()

# 保存结果时只保留必要列
final_factor[['TICKER_SYMBOL', 'last_date', 'new_overnight_factor']].to_csv(
    'new_overnight_factor.csv', index=False)