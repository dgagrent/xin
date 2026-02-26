"""
客户流失预测系统 - 完整测试脚本
作者：数据科学项目测试工具
日期：2026年
"""

import requests
import json
import time
import pandas as pd
from tabulate import tabulate
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

class ChurnPredictionTester:
    """客户流失预测API测试类"""
    
    def __init__(self, base_url="http://127.0.0.1:5000"):
        self.base_url = base_url
        self.results = []
        self.response_times = []
        
    def get_test_cases(self):
        """生成10条精心设计的测试数据"""
        
        # 基础测试数据 - 基于IBM Telco数据集的特征
        test_cases = [
            # 高风险客户 (预计流失概率 > 70%)
            {
                "customerID": "TEST-001",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 89.0,
                "TotalCharges": 89.0
            },
            # 高风险客户 - 高月费短合约
            {
                "customerID": "TEST-002",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 105.5,
                "TotalCharges": 316.5
            },
            # 中风险客户 - 混合特征
            {
                "customerID": "TEST-003",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 56.0,
                "TotalCharges": 672.0
            },
            # 中风险客户 - 中等时长中等费用
            {
                "customerID": "TEST-004",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 18,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 75.0,
                "TotalCharges": 1350.0
            },
            # 低风险客户 - 长期合约
            {
                "customerID": "TEST-005",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 48,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 25.0,
                "TotalCharges": 1200.0
            },
            # 低风险客户 - 长期用户低月费
            {
                "customerID": "TEST-006",
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 72,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 45.0,
                "TotalCharges": 3240.0
            },
            # 边缘测试 - 新客户（tenure=0）
            {
                "customerID": "TEST-007",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0,
                "TotalCharges": 0.0
            },
            # 边缘测试 - 高月费但长期合约
            {
                "customerID": "TEST-008",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 24,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 110.0,
                "TotalCharges": 2640.0
            },
            # 边缘测试 - 无网络服务
            {
                "customerID": "TEST-009",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 36,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 30.0,
                "TotalCharges": 1080.0
            },
            # 边缘测试 - 所有服务都购买
            {
                "customerID": "TEST-010",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 6,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 120.0,
                "TotalCharges": 720.0
            }
        ]
        
        return test_cases
    
    def test_single_prediction(self, test_data):
        """测试单条预测"""
        try:
            start_time = time.time()
            
            # 发送POST请求
            response = requests.post(
                f"{self.base_url}/predict",
                json=test_data,
                headers={"Content-Type": "application/json"},
                timeout=10  # 10秒超时
            )
            
            elapsed_time = time.time() - start_time
            self.response_times.append(elapsed_time)
            
            if response.status_code == 200:
                result = response.json()
                
                # 保存结果
                test_result = {
                    "customerID": test_data.get("customerID", "N/A"),
                    "tenure": test_data.get("tenure", "N/A"),
                    "MonthlyCharges": test_data.get("MonthlyCharges", "N/A"),
                    "Contract": test_data.get("Contract", "N/A"),
                    "prediction": result.get("churn_prediction", "N/A"),
                    "probability": result.get("churn_probability", "N/A"),
                    "risk_level": result.get("risk_level", "N/A"),
                    "response_time_ms": round(elapsed_time * 1000, 2),
                    "status": "成功"
                }
                
                return test_result
            else:
                print(f"  错误: 状态码 {response.status_code}, 响应: {response.text}")
                return {
                    "customerID": test_data.get("customerID", "N/A"),
                    "tenure": test_data.get("tenure", "N/A"),
                    "MonthlyCharges": test_data.get("MonthlyCharges", "N/A"),
                    "Contract": test_data.get("Contract", "N/A"),
                    "prediction": "N/A",
                    "probability": "N/A",
                    "risk_level": "N/A",
                    "response_time_ms": round(elapsed_time * 1000, 2),
                    "status": f"失败({response.status_code})"
                }
                
        except requests.exceptions.ConnectionError:
            print(f"  错误: 无法连接到服务器 {self.base_url}")
            return None
        except requests.exceptions.Timeout:
            print(f"  错误: 请求超时")
            return None
        except Exception as e:
            print(f"  错误: {str(e)}")
    
    def run_comprehensive_test(self):
        """Run comprehensive test suite"""
        print("=" * 70)
        print("Churn Prediction API - Comprehensive Test Suite")
        print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"API URL: {self.base_url}")
        print("=" * 70)
        
        # 1. Test API connectivity
        print("=" * 70)
        
        # 1. Test API connectivity
        print("\n1. Testing API connectivity...")
        try:
            health_response = requests.get(f"{self.base_url}/health", timeout=5)
            if health_response.status_code == 200:
                print("   [OK] API is running")
        except:
            print("   [FAIL] Cannot connect to API server")
            return
        
        # 2. Get test data
        
        # Get test data
        # 2. Get test data
        
        # 2. 获取测试数据
        test_cases = self.get_test_cases()
        print(f"\n2. 加载测试数据: {len(test_cases)} 条测试用例")
        
        # 3. 逐一测试预测功能
        print("\n3. 开始逐条预测测试...")
        successful_tests = 0
        
        for i, test_data in enumerate(test_cases, 1):
            print(f"\n  测试用例 #{i}: {test_data['customerID']}")
            print(f"    特征: 在网{test_data['tenure']}月, 月费${test_data['MonthlyCharges']}, 合约: {test_data['Contract']}")
            
            result = self.test_single_prediction(test_data)
            if result and result["status"] == "成功":
                successful_tests += 1
                self.results.append(result)
                print(f"    结果: 预测={result['prediction']}, 概率={result['probability']:.3f}, 风险={result['risk_level']}")
                print(f"    耗时: {result['response_time_ms']}ms")
            else:
                self.results.append(result)
        
        # 4. 性能测试
        print("\n4. 性能测试...")
        if self.response_times:
            avg_time = sum(self.response_times) / len(self.response_times)
            max_time = max(self.response_times)
            min_time = min(self.response_times)
            print(f"  平均响应时间: {avg_time*1000:.2f}ms")
            print(f"  最快响应时间: {min_time*1000:.2f}ms")
            print(f"  最慢响应时间: {max_time*1000:.2f}ms")
        
        # 5. 显示汇总结果
        print("\n5. 测试结果汇总")
        print("-" * 70)
        
        if self.results:
            # 转换为DataFrame便于显示
            df = pd.DataFrame(self.results)
            
            # 重新排列列顺序
            columns_order = ["customerID", "tenure", "MonthlyCharges", "Contract", 
                           "prediction", "probability", "risk_level", "response_time_ms", "status"]
            df = df[columns_order]
            
            # 使用tabulate美化输出
            print(tabulate(df, headers='keys', tablefmt='grid', showindex=False))
            
            # 统计成功率和预测分布
            success_rate = (successful_tests / len(test_cases)) * 100
            print(f"\n测试成功率: {success_rate:.1f}% ({successful_tests}/{len(test_cases)})")
            
            if successful_tests > 0:
                # 统计预测结果分布
                predictions = [r for r in self.results if r and r["prediction"] != "N/A"]
                if predictions:
                    churn_count = sum(1 for r in predictions if r["prediction"] == 1)
                    no_churn_count = sum(1 for r in predictions if r["prediction"] == 0)
                    print(f"预测为流失: {churn_count} 个客户")
                    print(f"预测为留存: {no_churn_count} 个客户")
                    
                    # 风险等级分布
                    risk_levels = {}
                    for r in predictions:
                        if r["risk_level"] in risk_levels:
                            risk_levels[r["risk_level"]] += 1
                        else:
                            risk_levels[r["risk_level"]] = 1
                    
                    print(f"风险等级分布: {risk_levels}")
        
        # 6. 生成测试报告
        print("\n6. 生成测试报告...")
        self.generate_test_report()
        
        print("\n" + "=" * 70)
        print("测试完成!")
        print("=" * 70)
    
    def generate_test_report(self):
        """生成测试报告"""
        if not self.results:
            print("  无测试结果可生成报告")
            return
        
        # 创建报告文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"test_report_{timestamp}.txt"
        
        with open(report_filename, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("客户流失预测系统 - 测试报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"API地址: {self.base_url}\n")
            f.write("=" * 70 + "\n\n")
            
            # 测试摘要
            successful_tests = sum(1 for r in self.results if r and r["status"] == "成功")
            total_tests = len(self.results)
            success_rate = (successful_tests / total_tests) * 100 if total_tests > 0 else 0
            
            f.write("测试摘要:\n")
            f.write(f"  总测试用例: {total_tests}\n")
            f.write(f"  成功测试: {successful_tests}\n")
            f.write(f"  失败测试: {total_tests - successful_tests}\n")
            f.write(f"  成功率: {success_rate:.1f}%\n\n")
            
            # 性能数据
            if self.response_times:
                avg_time = sum(self.response_times) / len(self.response_times)
                f.write(f"性能数据:\n")
                f.write(f"  平均响应时间: {avg_time*1000:.2f}ms\n")
                f.write(f"  最快响应时间: {min(self.response_times)*1000:.2f}ms\n")
                f.write(f"  最慢响应时间: {max(self.response_times)*1000:.2f}ms\n\n")
            
            # 详细结果
            f.write("详细测试结果:\n")
            f.write("-" * 70 + "\n")
            
            for i, result in enumerate(self.results, 1):
                if result:
                    f.write(f"测试用例 #{i}: {result['customerID']}\n")
                    f.write(f"  在网时长: {result['tenure']} 个月\n")
                    f.write(f"  月费: ${result['MonthlyCharges']}\n")
                    f.write(f"  合约类型: {result['Contract']}\n")
                    f.write(f"  预测结果: {result['prediction']}\n")
                    f.write(f"  流失概率: {result['probability']}\n")
                    f.write(f"  风险等级: {result['risk_level']}\n")
                    f.write(f"  响应时间: {result['response_time_ms']}ms\n")
                    f.write(f"  状态: {result['status']}\n")
                    f.write("-" * 50 + "\n")
            
            # 测试结论
            f.write("\n测试结论:\n")
            if success_rate == 100:
                f.write("  ✓ 所有测试用例均通过，API功能正常。\n")
            elif success_rate >= 80:
                f.write("  ⚠ 大部分测试用例通过，但存在部分失败案例。\n")
            else:
                f.write("  ✗ API存在较多问题，需要进一步调试。\n")
            
            if self.response_times and avg_time < 0.5:
                f.write("  ✓ API响应性能良好。\n")
            elif self.response_times and avg_time < 1.0:
                f.write("  ⚠ API响应性能一般，建议优化。\n")
            elif self.response_times:
                f.write("  ✗ API响应性能较差，需要优化。\n")
        
        print(f"  测试报告已保存到: {report_filename}")
        
        # 生成可视化图表（可选）
        self.generate_visualization()
    
    def generate_visualization(self):
        """Generate visualization charts"""
        try:
            predictions = [r for r in self.results if r and r["prediction"] != "N/A"]
            if len(predictions) < 3:
                return
            
            # Extract data
            probabilities = [r["probability"] for r in predictions if isinstance(r["probability"], (int, float))]
            response_times = [r["response_time_ms"] for r in predictions if "response_time_ms" in r]
            risk_levels = [r["risk_level"] for r in predictions]
            
            if probabilities:
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                
                # Chart 1: Probability Distribution Histogram
                axes[0, 0].hist(probabilities, bins=10, edgecolor='black', alpha=0.7, color='skyblue')
                axes[0, 0].axvline(x=0.5, color='red', linestyle='--', label='Threshold (0.5)')
                axes[0, 0].axvline(x=0.3, color='orange', linestyle='--', label='Threshold (0.3)')
                axes[0, 0].set_xlabel('Churn Probability')
                axes[0, 0].set_ylabel('Customer Count')
                axes[0, 0].set_title('Churn Probability Distribution')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
                
                # Chart 2: Response Time
                colors = ['lightcoral' if t > 500 else 'lightgreen' for t in response_times]
                axes[0, 1].bar(range(len(response_times)), response_times, color=colors, alpha=0.7)
                axes[0, 1].axhline(y=500, color='red', linestyle='--', label='500ms threshold')
                axes[0, 1].set_xlabel('Test Case')
                axes[0, 1].set_ylabel('Response Time (ms)')
                axes[0, 1].set_title('API Response Time')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)
                
                # Chart 3: Risk Level Pie Chart
                risk_counts = {'high': 0, 'medium': 0, 'low': 0}
                for r in risk_levels:
                    if r in risk_counts:
                        risk_counts[r] += 1
                
                axes[1, 0].pie(risk_counts.values(), labels=risk_counts.keys(), 
                              colors=['#ff6b6b', '#ffd93d', '#6bcf6b'],
                              autopct='%1.1f%%', startangle=90)
                axes[1, 0].set_title('Risk Level Distribution')
                
                # Chart 4: Prediction Results
                customer_ids = [r["customerID"][:8] for r in predictions]
                colors = ['#ff6b6b' if p >= 0.5 else '#ffd93d' if p >= 0.3 else '#6bcf6b' for p in probabilities]
                axes[1, 1].bar(customer_ids, [p*100 for p in probabilities], color=colors, alpha=0.7)
                axes[1, 1].axhline(y=50, color='red', linestyle='--', alpha=0.5)
                axes[1, 1].axhline(y=30, color='orange', linestyle='--', alpha=0.5)
                axes[1, 1].set_xlabel('Customer ID')
                axes[1, 1].set_ylabel('Churn Probability (%)')
                axes[1, 1].set_title('Prediction Results by Customer')
                axes[1, 1].tick_params(axis='x', rotation=45)
                axes[1, 1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig('test_results_visualization.png', dpi=300, bbox_inches='tight')
                print(f"  Visualization saved to: test_results_visualization.png")
                plt.close()
                
        except Exception as e:
            print(f"  Error generating visualization: {e}")

def main():
    # Main function
    api_base_url = "http://127.0.0.1:5000"
    api_base_url = "http://127.0.0.1:5000"

def main():
    """主函数"""
    # 可以在这里修改API地址
    # 例如：如果API运行在本地5000端口，使用 "http://127.0.0.1:5000"
    # 如果是其他地址或端口，相应修改
    api_base_url = "http://127.0.0.1:5000"
    
    # 创建测试器并运行测试
    tester = ChurnPredictionTester(base_url=api_base_url)
    tester.run_comprehensive_test()

if __name__ == "__main__":
    # 检查依赖
    try:
        import requests
        import pandas as pd
        from tabulate import tabulate
    except ImportError as e:
        print(f"缺少依赖包: {e}")
        print("请安装所需依赖: pip install requests pandas tabulate matplotlib")
        exit(1)
    
    main()