"""
Phase 11統合テスト実行ランナー

End-to-End統計検証フローの全体的なテスト実行と結果レポート生成
"""

import sys
import os
import time
from datetime import datetime
from typing import Dict, List, Any
import subprocess
import json

# テストモジュールの直接インポート
from test_end_to_end_validation import run_integration_tests
from test_statistical_significance_accuracy import run_statistical_accuracy_tests
from test_data_snooping_prevention import run_data_snooping_prevention_tests


class Phase11TestRunner:
    """Phase 11統合テストランナー"""
    
    def __init__(self):
        self.test_results = {}
        self.start_time = None
        self.end_time = None
        
    def run_all_tests(self) -> Dict[str, Any]:
        """全てのPhase 11テストを実行"""
        
        print("🚀 Starting Phase 11: Integration Tests and System Verification")
        print("=" * 80)
        
        self.start_time = datetime.now()
        
        # テストスイートの定義
        test_suites = [
            {
                'name': 'End-to-End Validation Flow',
                'description': 'Complete statistical validation workflow testing',
                'runner': run_integration_tests,
                'weight': 40  # 重要度の重み
            },
            {
                'name': 'Statistical Significance Accuracy',
                'description': 'Mathematical accuracy of statistical tests',
                'runner': run_statistical_accuracy_tests,
                'weight': 30
            },
            {
                'name': 'Data Snooping Prevention',
                'description': 'Data leakage and snooping prevention mechanisms',
                'runner': run_data_snooping_prevention_tests,
                'weight': 30
            }
        ]
        
        total_score = 0
        max_possible_score = sum(suite['weight'] for suite in test_suites)
        
        # 各テストスイートを実行
        for suite in test_suites:
            print(f"\n📋 Running: {suite['name']}")
            print(f"   Description: {suite['description']}")
            print("-" * 60)
            
            suite_start_time = time.time()
            
            try:
                # テスト実行
                result = suite['runner']()
                suite_duration = time.time() - suite_start_time
                
                # 戻り値の型に応じた処理
                if isinstance(result, int):
                    # 整数の場合は終了コードとして扱う
                    exit_code = result
                    success = (exit_code == 0)
                elif isinstance(result, bool):
                    # ブール値の場合は成功/失敗として扱う
                    success = result
                    exit_code = 0 if success else 1
                elif isinstance(result, dict):
                    # 辞書の場合は結果オブジェクトとして扱う
                    success = result.get('success', False)
                    exit_code = result.get('exit_code', 1 if not success else 0)
                else:
                    # その他の場合は失敗として扱う
                    success = False
                    exit_code = 1
                
                suite_score = suite['weight'] if success else 0
                total_score += suite_score
                
                self.test_results[suite['name']] = {
                    'success': success,
                    'exit_code': exit_code,
                    'duration': suite_duration,
                    'weight': suite['weight'],
                    'score': suite_score,
                    'description': suite['description']
                }
                
                # 結果表示
                status = "✅ PASSED" if success else "❌ FAILED"
                print(f"\n{status} - {suite['name']}")
                print(f"   Duration: {suite_duration:.2f}s")
                print(f"   Score: {suite_score}/{suite['weight']}")
                
            except Exception as e:
                # エラーハンドリング
                suite_duration = time.time() - suite_start_time
                
                self.test_results[suite['name']] = {
                    'success': False,
                    'exit_code': -1,
                    'duration': suite_duration,
                    'weight': suite['weight'],
                    'score': 0,
                    'error': str(e),
                    'description': suite['description']
                }
                
                print(f"\n❌ ERROR - {suite['name']}")
                print(f"   Error: {e}")
                print(f"   Duration: {suite_duration:.2f}s")
        
        self.end_time = datetime.now()
        
        # 総合結果の生成
        overall_result = self._generate_overall_result(total_score, max_possible_score)
        
        # 結果レポートの表示
        self._display_summary_report(overall_result)
        
        # JSONレポートの保存
        self._save_json_report(overall_result)
        
        return overall_result
    
    def _generate_overall_result(self, total_score: int, max_possible_score: int) -> Dict[str, Any]:
        """総合結果の生成"""
        
        success_count = sum(1 for result in self.test_results.values() if result['success'])
        total_count = len(self.test_results)
        success_rate = success_count / total_count if total_count > 0 else 0
        score_percentage = total_score / max_possible_score if max_possible_score > 0 else 0
        
        total_duration = (self.end_time - self.start_time).total_seconds()
        
        # 品質評価
        if score_percentage >= 0.9:
            quality_level = "EXCELLENT"
        elif score_percentage >= 0.8:
            quality_level = "GOOD"
        elif score_percentage >= 0.7:
            quality_level = "ACCEPTABLE"
        elif score_percentage >= 0.5:
            quality_level = "NEEDS_IMPROVEMENT"
        else:
            quality_level = "CRITICAL_ISSUES"
        
        return {
            'phase': 'Phase 11 - Integration Tests',
            'timestamp': self.end_time.isoformat(),
            'total_duration': total_duration,
            'test_suites': self.test_results,
            'summary': {
                'total_suites': total_count,
                'passed_suites': success_count,
                'failed_suites': total_count - success_count,
                'success_rate': success_rate,
                'total_score': total_score,
                'max_possible_score': max_possible_score,
                'score_percentage': score_percentage,
                'quality_level': quality_level
            }
        }
    
    def _display_summary_report(self, overall_result: Dict[str, Any]):
        """サマリーレポートの表示"""
        
        print("\n" + "=" * 80)
        print("📊 PHASE 11 INTEGRATION TEST SUMMARY REPORT")
        print("=" * 80)
        
        summary = overall_result['summary']
        
        print(f"🕒 Total Duration: {overall_result['total_duration']:.2f}s")
        print(f"📈 Overall Score: {summary['total_score']}/{summary['max_possible_score']} ({summary['score_percentage']:.1%})")
        print(f"✅ Success Rate: {summary['success_rate']:.1%} ({summary['passed_suites']}/{summary['total_suites']} suites)")
        print(f"🏆 Quality Level: {summary['quality_level']}")
        
        print("\n📋 Test Suite Details:")
        print("-" * 60)
        
        for suite_name, result in self.test_results.items():
            status_icon = "✅" if result['success'] else "❌"
            print(f"{status_icon} {suite_name}")
            print(f"   Score: {result['score']}/{result['weight']} | Duration: {result['duration']:.2f}s")
            
            if not result['success'] and 'error' in result:
                print(f"   Error: {result['error']}")
        
        print("\n" + "=" * 80)
        
        # 総合判定
        if summary['quality_level'] in ['EXCELLENT', 'GOOD']:
            print("🎉 CONGRATULATIONS! Phase 11 integration tests completed successfully!")
            print("   The STRATEGYFLIX system has passed comprehensive validation testing.")
        elif summary['quality_level'] == 'ACCEPTABLE':
            print("⚠️  Phase 11 tests completed with acceptable results.")
            print("   Some improvements may be needed before production deployment.")
        else:
            print("🚨 ATTENTION REQUIRED! Phase 11 tests revealed critical issues.")
            print("   Please address the failed tests before proceeding to production.")
        
        print("=" * 80)
    
    def _save_json_report(self, overall_result: Dict[str, Any]):
        """JSONレポートの保存"""
        
        # レポートディレクトリの作成
        report_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'reports', 'integration_tests')
        os.makedirs(report_dir, exist_ok=True)
        
        # ファイル名の生成
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"phase11_integration_test_report_{timestamp}.json"
        filepath = os.path.join(report_dir, filename)
        
        # JSONファイルの保存
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(overall_result, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"📄 Test report saved: {filepath}")
            
        except Exception as e:
            print(f"⚠️  Failed to save test report: {e}")
    
    def run_specific_test(self, test_name: str) -> Dict[str, Any]:
        """特定のテストのみを実行"""
        
        test_mapping = {
            'end-to-end': run_integration_tests,
            'statistical': run_statistical_accuracy_tests,
            'snooping': run_data_snooping_prevention_tests
        }
        
        if test_name.lower() not in test_mapping:
            print(f"❌ Unknown test: {test_name}")
            print(f"Available tests: {', '.join(test_mapping.keys())}")
            return {
                'success': False,
                'exit_code': 1,
                'error': f"Unknown test: {test_name}",
                'test_name': test_name
            }
        
        print(f"🚀 Running specific test: {test_name}")
        
        try:
            result = test_mapping[test_name.lower()]()
            
            # 戻り値の型に応じた処理
            if isinstance(result, int):
                # 整数の場合は終了コードとして扱う
                exit_code = result
                success = (exit_code == 0)
            elif isinstance(result, bool):
                # ブール値の場合は成功/失敗として扱う
                success = result
                exit_code = 0 if success else 1
            elif isinstance(result, dict):
                # 辞書の場合は結果オブジェクトとして扱う
                success = result.get('success', False)
                exit_code = result.get('exit_code', 1 if not success else 0)
            else:
                # その他の場合は失敗として扱う
                success = False
                exit_code = 1
            
            status = "✅ PASSED" if success else "❌ FAILED"
            print(f"\n{status} - {test_name} test")
            
            return {
                'success': success,
                'exit_code': exit_code,
                'test_name': test_name,
                'result': result
            }
            
        except Exception as e:
            print(f"❌ ERROR running {test_name} test: {e}")
            return {
                'success': False,
                'exit_code': 1,
                'error': str(e),
                'test_name': test_name
            }


def main():
    """メイン関数"""
    
    runner = Phase11TestRunner()
    
    # コマンドライン引数の処理
    if len(sys.argv) > 1:
        test_name = sys.argv[1]
        test_result = runner.run_specific_test(test_name)
        
        # 特定テストの結果に基づいて終了コードを設定
        if test_result['success']:
            sys.exit(0)  # 成功
        else:
            sys.exit(1)  # 失敗
    else:
        # 全テストの実行
        overall_result = runner.run_all_tests()
        
        # 終了コードの設定
        if overall_result['summary']['quality_level'] in ['EXCELLENT', 'GOOD', 'ACCEPTABLE']:
            sys.exit(0)  # 成功
        else:
            sys.exit(1)  # 失敗


if __name__ == "__main__":
    main()