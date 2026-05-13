import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 参数配置
data_path = "/Users/zhangshuhao/Desktop/quant/cleaned_data"
start_date = '2014-01-01'
end_date = '2023-12-31'
lookback = 20  # 回看20个交易日
quantiles = 5   # 分为5组

# 预处理函数：计算隔夜收益率和昨日换手率，并格式化股票代码
def preprocess_stock_data(file_path):
    df = pd.read_csv(file_path)
    df['TRADE_DATE'] = pd.to_datetime(df['TRADE_DATE'])
    df = df.sort_values('TRADE_DATE').reset_index(drop=True)

    # 格式化股票代码（假定原始代码为纯数字）
    # 注意：需要根据实际数据确认交易所判断逻辑
    df['TICKER_SYMBOL'] = df['TICKER_SYMBOL'].astype(str).str.zfill(6)
    df['exchange_suffix'] = np.where(
        df['TICKER_SYMBOL'].str.startswith(('0', '3')), 
        'XSHE',  # 深交所
        'XSHG'   # 上交所（以6开头）
    )
    df['TICKER_SYMBOL'] = df['TICKER_SYMBOL'] + '.' + df['exchange_suffix']

    # 计算隔夜收益率
    df['overnight_ret'] = df['OPEN_PRICE'] / df['PRE_CLOSE_PRICE'] - 1

    # 计算昨日换手率
    df['prev_turnover'] = df['TURNOVER_RATE'].shift(1)

    # 过滤停牌及无效数据
    df = df[df['is_paused'] == 0]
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
month_ends = merged_df.groupby(pd.Grouper(key='TRADE_DATE', freq='ME')).max().index

# 主计算逻辑
results = []
for month_end in tqdm(month_ends):
    month_data = merged_df[merged_df['TRADE_DATE'] <= month_end]

    def calculate_factors(group):
        subset = group.tail(lookback)
        if len(subset) < lookback:
            return None

        sorted_subset = subset.sort_values('prev_turnover')
        split_indices = np.array_split(sorted_subset.index, quantiles)
        factors = [sorted_subset.loc[idx, 'overnight_ret'].mean() for idx in split_indices]
        
        return pd.Series({
            'factor1': factors[0],
            'factor5': factors[-1],
            'last_date': month_end
        })

    stock_factors = month_data.groupby('TICKER_SYMBOL').apply(calculate_factors).dropna()
    
    # 标准化处理
    for col in ['factor1', 'factor5']:
        stock_factors[f'{col}_z'] = (stock_factors[col] - stock_factors[col].mean()) / stock_factors[col].std()
    
    stock_factors['new_overnight_factor'] = stock_factors['factor1_z'] - stock_factors['factor5_z']
    results.append(stock_factors[['last_date', 'new_overnight_factor']])

# 合并结果并转换格式
final_factor = pd.concat(results)
factor_matrix = final_factor.reset_index().pivot(
    index='last_date', 
    columns='TICKER_SYMBOL', 
    values='new_overnight_factor'
).sort_index()

# 筛选有效日期
factor_matrix = factor_matrix.loc[~factor_matrix.index.duplicated(keep='last')]
factor_matrix = factor_matrix[(factor_matrix.index >= start_date) & (factor_matrix.index <= end_date)]

print(factor_matrix.head())

# 保存结果
factor_matrix.to_csv('formatted_overnight_factor.csv')
