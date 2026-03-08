#!/usr/bin/env python3
"""
Test Runner for Action Classification Loader

This script provides an easy way to run all the loader tests
with different options and configurations.
"""

import os
import sys
import argparse
import subprocess
import time

def run_test(script_name, description):
    """Run a test script and return success status"""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run([
            sys.executable, script_name
        ], capture_output=True, text=True, timeout=300)  # 5 minute timeout
        
        elapsed_time = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ {description} - PASSED ({elapsed_time:.1f}s)")
            if result.stdout:
                print("Output:")
                print(result.stdout)
            return True
        else:
            print(f"❌ {description} - FAILED ({elapsed_time:.1f}s)")
            if result.stderr:
                print("Error output:")
                print(result.stderr)
            if result.stdout:
                print("Standard output:")
                print(result.stdout)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} - TIMEOUT (300s)")
        return False
    except Exception as e:
        print(f"💥 {description} - ERROR: {e}")
        return False

def main():
    """Main test runner function"""
    parser = argparse.ArgumentParser(description='Run Action Classification Loader Tests')
    parser.add_argument('--test', choices=['simple', 'detailed', 'validate', 'all'], 
                       default='all', help='Which test to run')
    parser.add_argument('--verbose', '-v', action='store_true', 
                       help='Show verbose output')
    
    args = parser.parse_args()
    
    print("ACTION CLASSIFICATION LOADER TEST SUITE")
    print("=" * 60)
    print(f"Running test: {args.test}")
    print(f"Verbose mode: {args.verbose}")
    
    # Change to the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Define tests
    tests = [
        ('simple_test.py', 'Simple Loader Test'),
        ('validate_data.py', 'Data Validation Test'),
        ('test_loader.py', 'Comprehensive Test')
    ]
    
    # Run tests based on selection
    if args.test == 'all':
        tests_to_run = tests
    elif args.test == 'simple':
        tests_to_run = [tests[0]]
    elif args.test == 'validate':
        tests_to_run = [tests[1]]
    elif args.test == 'detailed':
        tests_to_run = [tests[2]]
    
    # Run the tests
    results = []
    for script, description in tests_to_run:
        if os.path.exists(script):
            success = run_test(script, description)
            results.append((description, success))
        else:
            print(f"⚠️  Script not found: {script}")
            results.append((description, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for description, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status:10} - {description}")
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("💥 Some tests failed!")
        return 1

if __name__ == "__main__":
    exit(main())
