import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import datetime
from data_fetcher import AShareDataManager
from strategy_engine import EnsembleLearningStrategy

st.set_page_config(page_title="量化交易系统 Pro+", layout="wide")
st.title("📈 AI 集成交易系统")

# --- 侧边栏 ---
st.sidebar.header("⚙️ 系统设置")
default_watchlist = "000001, 600519, 513050, 000858"
watchlist_input = st.sidebar.text_input("自选股池 (逗号分隔)", value=default_watchlist)
watchlist = [s.strip() for s in watchlist_input.split(',')]
symbol = st.sidebar.selectbox("👀 当前分析标的", watchlist)

today = datetime.date.today()
start_date = st.sidebar.text_input("开始日期", value=(today - datetime.timedelta(days=1000)).strftime("%Y%m%d")) # 默认拉长到差不多3年数据
end_date = st.sidebar.text_input("结束日期", value=today.strftime("%Y%m%d"))
learning_rate = st.sidebar.slider("AI 学习率 (敏感度)", 0.1, 2.0, 0.4, 0.1)

# --- 运行主逻辑 ---
if st.sidebar.button("启动深度回测与学习"):
    with st.spinner(f"正在对 {symbol} 进行历史回测..."):
        data = AShareDataManager.get_daily_data(symbol, start_date, end_date)
        
        if data.empty or len(data) < 60:
            st.error("数据不足，无法完成模型训练。")
        else:
            engine = EnsembleLearningStrategy(data, learning_rate=learning_rate)
            # 接收新增的回测结果
            result_df, final_weights, metrics, trades_df = engine.run()
            
            # ==========================================
            # 模块 1：回测成绩单 (核心验证区)
            # ==========================================
            st.subheader(f"🏆 策略历史回测报告 (标的: {symbol})")
            if metrics:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("💰 策略总收益", metrics['策略总收益'])
                col2.metric("🎯 交易胜率", metrics['胜率'])
                col3.metric("📉 最大回撤 (最惨时亏损)", metrics['最大回撤'])
                col4.metric("🔄 交易次数", metrics['总交易次数'])
                
                # 资金曲线和K线图放在一起画
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                                    vertical_spacing=0.05, row_heights=[0.7, 0.3])
                
                # 上图：K线与买卖点
                fig.add_trace(go.Candlestick(x=result_df.index, open=result_df['Open'], high=result_df['High'], low=result_df['Low'], close=result_df['Close'], name='K线'), row=1, col=1)
                fig.add_trace(go.Scatter(x=result_df.index, y=result_df['MA20'], line=dict(color='blue', width=1), name='生命线(MA20)'), row=1, col=1)
                
                buy_points = result_df[result_df['Final_Buy_Signal'] == 1]
                fig.add_trace(go.Scatter(x=buy_points.index, y=buy_points['Low'] * 0.95, mode='markers', marker=dict(symbol='triangle-up', size=14, color='red'), name='买入'), row=1, col=1)
                
                sell_points = result_df[result_df['Final_Sell_Signal'] == 1]
                fig.add_trace(go.Scatter(x=sell_points.index, y=sell_points['High'] * 1.05, mode='markers', marker=dict(symbol='triangle-down', size=14, color='green'), name='卖出'), row=1, col=1)
                
                # 下图：资金增长曲线
                fig.add_trace(go.Scatter(x=result_df.index, y=result_df['Equity'], line=dict(color='purple', width=2), name='资金净值', fill='tozeroy'), row=2, col=1)
                
                fig.update_layout(height=800, xaxis_rangeslider_visible=False, template="plotly_white", title="行情走势 vs 资金增长曲线")
                st.plotly_chart(fig, use_container_width=True)
                
                # 展开查看交易明细
                with st.expander("📝 查看每一笔交易的明细账单"):
                    # 把小数转换成百分比显示更好看
                    trades_df['盈亏比例'] = (trades_df['盈亏比例'] * 100).map("{:.2f}%".format)
                    st.dataframe(trades_df, use_container_width=True)
            else:
                st.warning("这段时间内没有触发任何完整的买卖交易。")
            
            st.markdown("---")
            
            # ==========================================
            # 模块 2：AI 权重与当下决策 (保持不变)
            # ==========================================
            latest = result_df.iloc[-1]
            latest_date = result_df.index[-1].strftime("%Y-%m-%d")
            
            st.subheader(f"🎯 今天的操作建议 (截至 {latest_date})")
            cols = st.columns(3)
            cols[0].metric("最新收盘价", f"{latest['Close']:.2f}")
            cols[1].metric("当前综合买入评分", f"{latest['Buy_Score']:.1f} / 100")
            
            if latest['Final_Buy_Signal']:
                cols[2].success("🔥 AI 强烈建议：买入！")
            elif latest['Final_Sell_Signal']:
                cols[2].error("🚨 AI 警报：建议清仓！")
            else:
                cols[2].info("⏳ 观望中，按兵不动。")