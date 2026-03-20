# strategy_engine.py
import pandas as pd
import numpy as np

class EnsembleLearningStrategy:
    """
    带状态机、冷却期、自学习与【完整回测模块】的实战系统
    """
    def __init__(self, data: pd.DataFrame, learning_rate: float = 0.5):
        self.data = data.copy()
        self.lr = learning_rate
        
        self.strategy_names = [
            '多级别共振', '量价突破', 'ATR通道', 'PA回踩', 'EMA交叉', 
            'MACD共振', '斐波那契周期', '自适应均线', '基础均线', '超短线', 'SMC聪明钱'
        ]
        self.weights = {name: 100.0 / len(self.strategy_names) for name in self.strategy_names}
        self.weight_history = []
        
        # 新增：用于记录每一笔具体交易的清单
        self.trade_log = []

    def calculate_indicators(self):
        """计算基础指标（代码与之前一致）"""
        df = self.data
        df['MA5'] = df['Close'].rolling(5).mean()
        df['MA20'] = df['Close'].rolling(20).mean()
        df['MA60'] = df['Close'].rolling(60).mean()
        df['Vol_MA60'] = df['Volume'].rolling(60).mean()
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift(1)), abs(df['Low'] - df['Close'].shift(1))))
        df['ATR'] = df['TR'].rolling(14).mean()
        df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = df['EMA12'] - df['EMA26']
        df['Fibo13'] = df['Close'].rolling(13).mean()
        df['Fibo34'] = df['Close'].rolling(34).mean()
        df['Swing_High'] = df['High'].rolling(20).max().shift(1)
        df['Swing_Low'] = df['Low'].rolling(20).min().shift(1)
        df['Future_5d_Return'] = df['Close'].shift(-5) / df['Close'] - 1.0
        self.data = df

    def generate_buy_votes(self):
        """生成投票信号（代码与之前一致）"""
        df = self.data
        s1 = (df['MA5'] > df['MA20']) & (df['Close'] > df['MA60'])
        s2 = (df['MA5'] > df['MA20']) & (df['Volume'] > df['Vol_MA60'] * 2)
        s3 = (df['MA5'] > df['MA20']) & (df['ATR'] > df['ATR'].rolling(20).mean())
        pa_engulfing = (df['Close'] > df['Open']) & (df['Close'].shift(1) < df['Open'].shift(1)) & (df['Close'] > df['Open'].shift(1))
        s4 = (df['MA5'] > df['MA20']) & pa_engulfing & (abs(df['Low'] - df['MA20']) / df['MA20'] < 0.02)
        s5 = (df['EMA12'] > df['EMA26'])
        s6 = (df['MA5'] > df['MA20']) & (df['MACD'] > 0)
        s7 = (df['Fibo13'] > df['Fibo34'])
        s8 = (df['MA5'] > df['MA20']) & (df['TR'] < df['ATR'])
        s9 = (df['MA5'] > df['MA20']) & (df['MA5'].shift(1) <= df['MA20'].shift(1))
        s10 = (df['Close'] > df['Close'].shift(1)) & (df['Close'].shift(1) > df['Close'].shift(2))
        s11 = (df['Close'] > df['Swing_High']) & (df['Low'] > df['High'].shift(2))

        return pd.DataFrame({
            '多级别共振': s1, '量价突破': s2, 'ATR通道': s3, 'PA回踩': s4, 'EMA交叉': s5,
            'MACD共振': s6, '斐波那契周期': s7, '自适应均线': s8, '基础均线': s9, '超短线': s10, 'SMC聪明钱': s11
        }).astype(int)

    def execute_state_machine(self, votes_df):
        """带有资金曲线记录的执行器"""
        df = self.data
        n = len(df)
        
        buy_signals = np.zeros(n)
        sell_signals = np.zeros(n)
        total_scores = np.zeros(n)
        
        # 新增：记录每天的资金净值（初始资金设为 1.0，即100%）
        equity_curve = np.ones(n) 
        current_capital = 1.0
        
        position = 0          
        entry_price = 0.0     
        highest_price = 0.0   
        cooldown_days = 0     
        buy_date = None       # 记录买入日期
        
        for i in range(60, n):
            current_row = df.iloc[i]
            current_date = df.index[i]
            
            # --- AI 学习 ---
            current_votes = votes_df.iloc[i]
            score = sum(current_votes[name] * self.weights[name] for name in self.strategy_names)
            total_scores[i] = score
            
            if i >= 5:
                past_idx = i - 5
                future_return = df['Future_5d_Return'].iloc[past_idx]
                past_votes = votes_df.iloc[past_idx]
                if total_scores[past_idx] >= 60 and not pd.isna(future_return):
                    reward = 1 if future_return > 0 else -1
                    for name in self.strategy_names:
                        if past_votes[name] == 1:
                            self.weights[name] += reward * self.lr
                            self.weights[name] = max(0.1, self.weights[name])
                    total_weight = sum(self.weights.values())
                    for name in self.strategy_names:
                        self.weights[name] = (self.weights[name] / total_weight) * 100
            
            self.weight_history.append(self.weights.copy())
            
            # --- 资金结算（每天计算盈亏） ---
            if position == 1:
                # 今天的收盘价除以昨天的收盘价，算出今天的涨跌幅，乘进总资金里
                daily_return = current_row['Close'] / df['Close'].iloc[i-1]
                current_capital *= daily_return
            equity_curve[i] = current_capital
            
            # --- 交易执行 ---
            if cooldown_days > 0:
                cooldown_days -= 1
                if position == 1:
                    highest_price = max(highest_price, current_row['High'])
                continue 
                
            if position == 0:
                if score >= 60:
                    buy_signals[i] = 1
                    position = 1
                    entry_price = current_row['Close']
                    highest_price = current_row['High']
                    buy_date = current_date # 记下买入哪天
                    cooldown_days = 5  
                    
            elif position == 1:
                highest_price = max(highest_price, current_row['High'])
                
                sell_stop = current_row['Close'] < (entry_price * 0.95) 
                sell_ma = current_row['Close'] < current_row['MA20']    
                sell_drawdown = current_row['Close'] < (highest_price * 0.92) 
                sell_structure = current_row['Close'] < current_row['Swing_Low'] 
                
                high_profit = current_row['Close'] > (entry_price * 1.10)
                huge_volume = current_row['Volume'] > current_row['Vol_MA60'] * 2
                big_drop = (current_row['Open'] - current_row['Close']) / current_row['Open'] > 0.04
                sell_climax = high_profit and huge_volume and big_drop 
                
                sell_votes_count = int(sell_ma) + int(sell_drawdown) + int(sell_structure) + int(sell_climax)
                
                if sell_stop or (sell_votes_count >= 2): 
                    sell_signals[i] = 1
                    position = 0
                    sell_price = current_row['Close']
                    
                    # 卖出时，把这笔交易记录到小本本上
                    trade_return = (sell_price - entry_price) / entry_price
                    self.trade_log.append({
                        '买入日期': buy_date.strftime('%Y-%m-%d'),
                        '买入价': round(entry_price, 2),
                        '卖出日期': current_date.strftime('%Y-%m-%d'),
                        '卖出价': round(sell_price, 2),
                        '盈亏比例': trade_return
                    })
                    
                    entry_price = 0.0
                    cooldown_days = 5  
                    
        df['Buy_Score'] = total_scores
        df['Final_Buy_Signal'] = buy_signals
        df['Final_Sell_Signal'] = sell_signals
        df['Equity'] = equity_curve # 把资金曲线加进数据表里
        
        pad_length = len(df) - len(self.weight_history)
        if pad_length > 0:
            self.weight_history = [self.weights.copy()] * pad_length + self.weight_history
            
        return df

    def get_backtest_metrics(self):
        """计算回测的最终成绩单"""
        if not self.trade_log:
            return None, pd.DataFrame()
            
        trades_df = pd.DataFrame(self.trade_log)
        
        # 计算核心指标
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['盈亏比例'] > 0])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # 资金曲线处理
        equity = self.data['Equity'].dropna()
        total_return = equity.iloc[-1] - 1.0 # 总收益
        
        # 计算最大回撤（最高点跌下来的最大幅度）
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        metrics = {
            '总交易次数': total_trades,
            '胜率': f"{win_rate * 100:.1f}%",
            '策略总收益': f"{total_return * 100:.1f}%",
            '最大回撤': f"{max_drawdown * 100:.1f}%"
        }
        return metrics, trades_df

    def run(self):
        df = self.data.dropna().copy()
        if len(df) < 60:
            return df, {}, None, None
            
        self.calculate_indicators()
        votes_df = self.generate_buy_votes()
        df = self.execute_state_machine(votes_df)
        
        # 获取回测成绩
        metrics, trades_df = self.get_backtest_metrics()
        
        return df, self.weights, metrics, trades_df