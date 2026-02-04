"""
Calculator tool for mathematical operations.

Supports:
- Basic operations: +, -, *, /
- Percentages: "25% of 500"
- Advanced functions: sqrt, sin, cos, tan, log, ln
- Constants: pi, e
- Parentheses and order of operations

Security:
- Uses safe eval with restricted namespace
- Only math operations allowed
- No file/system access
"""

from langchain_core.tools import tool
import re
import math


@tool
def calculator(input: str) -> str:
    """
    Perform mathematical calculations including basic operations, percentages, and functions.
    
    Supports:
    - Basic: 5 + 3, 10 - 2, 4 * 6, 20 / 4
    - Percentages: 25% of 500, 10% of 1000
    - Functions: sqrt(16), sin(90), cos(0), tan(45)
    - Constants: pi, e
    - Complex: (5 + 3) * 2, sqrt(25) + 10
    
    Args:
        input: Mathematical expression as string
    
    Returns:
        Formatted result with equation and answer
    
    Examples:
        calculator.invoke({"input": "25% of 500"})  # Returns: "25% of 500 = 125"
        calculator.invoke({"input": "sqrt(16) + 5"})  # Returns: "sqrt(16) + 5 = 9"
        calculator.invoke({"input": "15 * 234"})  # Returns: "15 * 234 = 3510"
    """
    try:
        expr = input.lower().strip()
        original_expr = input  # Keep original for display
        
        # ───────────────────────────────────────────────────────────
        # Handle percentage calculations specially
        # ───────────────────────────────────────────────────────────
        percent_match = re.match(r'(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)', expr)
        if percent_match:
            percent = float(percent_match.group(1))
            value = float(percent_match.group(2))
            result = (percent / 100) * value
            
            # Format nicely
            if result == int(result):
                result = int(result)
            
            return f"🧮 **{original_expr} = {result}**"
        
        # ───────────────────────────────────────────────────────────
        # Replace common math notation with Python syntax
        # ───────────────────────────────────────────────────────────
        replacements = {
            'sqrt': 'math.sqrt',
            'sin': 'math.sin',
            'cos': 'math.cos',
            'tan': 'math.tan',
            'log': 'math.log10',
            'ln': 'math.log',
            'pi': 'math.pi',
            'e': 'math.e',
            '^': '**',         # Exponentiation
            'x': '*',          # Multiplication
            '×': '*',          # Multiplication symbol
            '÷': '/',          # Division symbol
        }
        
        for old, new in replacements.items():
            expr = expr.replace(old, new)
        
        # ───────────────────────────────────────────────────────────
        # Safe evaluation with restricted namespace
        # ───────────────────────────────────────────────────────────
        # Only allow math module and basic operations
        # No file access, no imports, no dangerous functions
        allowed_names = {
            "__builtins__": {},  # Remove all builtins
            "math": math         # Only allow math module
        }
        
        result = eval(expr, allowed_names)
        
        # ───────────────────────────────────────────────────────────
        # Format result nicely
        # ───────────────────────────────────────────────────────────
        if isinstance(result, float):
            # If result is a whole number, show as int
            if result == int(result):
                result = int(result)
            else:
                # Round to 6 decimal places
                result = round(result, 6)
                # Remove trailing zeros
                result = float(str(result).rstrip('0').rstrip('.'))
        
        return f"🧮 **{original_expr} = {result}**"
    
    except ZeroDivisionError:
        return "❌ Error: Division by zero is not allowed."
    
    except ValueError as e:
        return f"❌ Math error: {str(e)}. Check if the operation is valid."
    
    except SyntaxError:
        return f"❌ Syntax error: '{input}' is not a valid expression. Use format like: 5 + 3, sqrt(16), 25% of 500"
    
    except NameError as e:
        return f"❌ Unknown function or variable in '{input}'. Available: +, -, *, /, sqrt, sin, cos, tan, log, ln, pi, e"
    
    except Exception as e:
        return f"❌ Calculation error: {str(e)}. Please check your expression."


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the calculator tool:
    python backend/app/tools/calculator.py
    """
    
    print("=" * 70)
    print("TESTING CALCULATOR TOOL")
    print("=" * 70)
    
    # Test cases
    test_cases = [
        # Basic operations
        "5 + 3",
        "10 - 2",
        "4 * 6",
        "20 / 4",
        
        # Percentages
        "25% of 500",
        "10% of 1000",
        "15.5% of 200",
        
        # Functions
        "sqrt(16)",
        "sqrt(25) + 5",
        
        # Complex expressions
        "(5 + 3) * 2",
        "10 * (5 + 3)",
        
        # Constants
        "pi",
        "e",
        "2 * pi",
        
        # Real-world examples
        "15 * 234",
        "1000 / 12",
        
        # Edge cases
        "0 / 5",  # Should work
        # "5 / 0",  # Would error (uncomment to test)
    ]
    
    for i, expr in enumerate(test_cases, 1):
        print(f"\n{i}. Expression: {expr}")
        print("-" * 70)
        
        try:
            result = calculator.invoke({"input": expr})
            print(result)
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n" + "=" * 70)
    print("✓ Calculator test complete!")
    print("=" * 70)
    
    # Usage examples
    print("\n💡 Usage Examples:")
    print("  Basic: '5 + 3', '10 * 20', '100 / 5'")
    print("  Percentages: '25% of 500', '10% of 1000'")
    print("  Functions: 'sqrt(16)', 'sqrt(25) + 10'")
    print("  Complex: '(5 + 3) * 2', '10 * (sqrt(16) + 5)'")
    print("  Constants: 'pi', 'e', '2 * pi'")