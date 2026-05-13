import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 参数配置
data_path = "/Users/zhangshuhao/Desktop/quant/cleaned_data"
start_date = '2014-01-01'
end_date = '2023-12-31'
lookback = 20  # 回看20个交易日

def preprocess_stock_data(file_path):
    df = pd.read_csv(file_path)
    df['TRADE_DATE'] = pd.to_datetime(df['TRADE_DATE'])
    df = df.sort_values('TRADE_DATE').reset_index(drop=True)

    # 格式化股票代码
    df['TICKER_SYMBOL'] = df['TICKER_SYMBOL'].astype(str).str.zfill(6)
    df['exchange_suffix'] = np.where(
        df['TICKER_SYMBOL'].str.startswith(('0', '3')), 
        'XSHE', 'XSHG'
    )
    df['TICKER_SYMBOL'] = df['TICKER_SYMBOL'] + '.' + df['exchange_suffix']

    # 计算隔夜收益率
    df['overnight_ret'] = df['OPEN_PRICE'] / df['PRE_CLOSE_PRICE'] - 1

    # 过滤停牌及无效数据
    df = df[df['is_paused'] == 0]
    df = df[df['overnight_ret'].notna()]

    return df[['TICKER_SYMBOL', 'TRADE_DATE', 'overnight_ret']]

# 读取并合并全量数据
all_data = []
for file in tqdm(os.listdir(data_path)):
    if file.endswith('.csv'):
        file_path = os.path.join(data_path, file)
        stock_df = preprocess_stock_data(file_path)
        all_data.append(stock_df)

merged_df = pd.concat(all_data).sort_values(['TRADE_DATE', 'TICKER_SYMBOL'])

# 生成月末截面日期序列
month_ends = merged_df.groupby(pd.Grouper(key='TRADE_DATE', freq='ME')).max().index

# 主计算逻辑
results = []
for month_end in tqdm(month_ends):
    month_data = merged_df[merged_df['TRADE_DATE'] <= month_end]
    
    def calculate_traditional_factor(group):
        subset = group.tail(lookback)
        if len(subset) < lookback:
            return None
        
        # 计算传统隔夜因子：过去20日隔夜收益累计
        cumulative_ret = (1 + subset['overnight_ret']).prod() - 1
        return pd.Series({
            'last_date': month_end,
            'traditional_overnight_factor': cumulative_ret
        })
    
    stock_factors = month_data.groupby('TICKER_SYMBOL').apply(calculate_traditional_factor).dropna()
    results.append(stock_factors)

# 合并结果并转换格式
final_factor = pd.concat(results)
factor_matrix = final_factor.reset_index().pivot(
    index='last_date', 
    columns='TICKER_SYMBOL', 
    values='traditional_overnight_factor'
).sort_index()

# 筛选有效日期
factor_matrix = factor_matrix.loc[~factor_matrix.index.duplicated(keep='last')]
factor_matrix = factor_matrix[(factor_matrix.index >= start_date) & (factor_matrix.index <= end_date)]

print(factor_matrix.head())

# 保存结果
factor_matrix.to_csv('traditional_overnight_factor.csv')
