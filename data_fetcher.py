# data_fetcher.py
import yfinance as yf
import pandas as pd

class AShareDataManager:
    """A股数据获取模块（国际版：彻底解决国内接口屏蔽问题）"""
    
    @staticmethod
    def get_daily_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取A股历史日线数据
        :param symbol: 股票代码 (如 '000001' 或 '600519')
        :param start_date: 开始日期 'YYYYMMDD'
        :param end_date: 结束日期 'YYYYMMDD'
        """
        # 智能转换 A股及ETF Ticker 格式 (雅虎财经标准)
        # 6开头是沪市A股，5开头是沪市ETF (如 513050)
        if symbol.startswith(('6', '5')):
            ticker = f"{symbol}.SS"  # 上海证券交易所
        # 0开头是深市主板，3开头是创业板，1开头是深市ETF (如 159915)
        elif symbol.startswith(('0', '3', '1')):
            ticker = f"{symbol}.SZ"  # 深圳证券交易所
        # 北京交易所 (4或8开头)
        elif symbol.startswith(('4', '8')):
            ticker = f"{symbol}.BJ"
        else:
            ticker = symbol # 如果用户直接输入了带后缀的，就直接用
            
        # yfinance 需要的日期格式是 YYYY-MM-DD
        start_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
        end_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
        
        print(f"正在通过全球接口获取 {ticker} 从 {start_fmt} 到 {end_fmt} 的数据...")
        
        try:
            # 下载数据，关闭进度条保持终端整洁
            df = yf.download(ticker, start=start_fmt, end=end_fmt, progress=False)
            
            if df.empty:
                print("⚠️ 获取的数据为空，请检查股票代码或日期。")
                return pd.DataFrame()
                
            # 处理 yfinance 新版本的 MultiIndex 列名问题
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
                
            # 提取量化回测需要的核心列
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
            print(f"✅ 数据获取成功！共 {len(df)} 条记录。")
            return df
            
        except Exception as e:
            print(f"❌ 获取失败，错误信息: {e}")
            return pd.DataFrame()

# ================= 测试代码 =================
if __name__ == "__main__":
    # 直接运行此文件进行测试
    data = AShareDataManager.get_daily_data("000001", "20230101", "20231231")
    if not data.empty:
        print(data.head())