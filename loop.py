import subprocess
import os
import re
from anthropic import Anthropic
from dotenv import load_dotenv

# Configuration
PYTHON_EXEC = "/opt/miniconda3/envs/myenv/bin/python" 
ITERATIONS = 10
BEST_SCORE = 0.4087

# Pricing for Claude 3.5 Sonnet
INPUT_COST_PER_M = 3.00
OUTPUT_COST_PER_M = 15.00

# Initialize Anthropic Client
load_dotenv()
client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

def run_loop():
    global BEST_SCORE
    session_cost = 0.0
    
    with open("program.md", "r") as f:
        system_prompt = f.read()

    messages = [
        {"role": "user", "content": f"Write the next iteration of train.py to beat the current best F1 score of {BEST_SCORE}. \n\nTo push the score higher, you must focus on advanced feature engineering for behavioral data:\n1. Engineer deep interaction features (e.g., velocity, ratios like keystrokes_per_second, mouse_to_scroll_ratio).\n2. Aggressively handle the class imbalance using techniques like SMOTE, class_weight tuning, or undersampling.\n3. Drop 'ip_address', 'referrer_url', and 'page_url' entirely to avoid high-cardinality explosions.\n\nEnsure your script prints the detailed evaluation report (Precision, Recall, TNR, FPR, Confusion Matrix) before printing the final F1 score, as outlined in the rules. First, briefly explain your thought process. Then, provide the complete new script inside a single ```python code block."}
    ]

    for i in range(1, ITERATIONS + 1):
        print(f"\n{'='*50}\n--- Starting Iteration {i}/{ITERATIONS} ---\n{'='*50}")
        
        print("🤖 Agent is thinking...")
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=3000, 
            system=system_prompt,
            messages=messages
        )
        
        # Cost Tracking
        in_tokens = response.usage.input_tokens
        out_tokens = response.usage.output_tokens
        msg_cost = (in_tokens / 1_000_000 * INPUT_COST_PER_M) + (out_tokens / 1_000_000 * OUTPUT_COST_PER_M)
        session_cost += msg_cost
        
        full_response = response.content[0].text.strip()
        
        # Regex to extract code and hide it from the terminal
        code_match = re.search(r"```python\n(.*?)\n```", full_response, re.DOTALL)
        
        if code_match:
            new_code = code_match.group(1)
            strategy_text = re.sub(r"```python\n.*?\n```", "\n[... Code successfully generated and saved to train.py ...]", full_response, flags=re.DOTALL)
        else:
            new_code = full_response
            strategy_text = full_response + "\n[⚠️ Warning: No code block detected]"
            
        print("\n🧠 Agent's Strategy:")
        print(strategy_text.strip())
        print("\n" + "-"*50)
            
        with open("train.py", "w") as f:
            f.write(new_code)
            
        print("⚙️  Running execution node...")
        result = subprocess.run([PYTHON_EXEC, "train.py"], capture_output=True, text=True)
        
        output = result.stdout
        error = result.stderr
        
        if error and not output:
            print(f"❌ Execution failed:\n{error[:500]}...")
            print("⏪ Reverting broken code via Git...")
            subprocess.run(["git", "checkout", "train.py"], capture_output=True)
            feedback = f"The script crashed with this error:\n{error}\nExplain why it failed, fix the error, and try again. Provide the script inside a ```python block."
        else:
            print(output.strip())
            match = re.search(r"Validation F1 Score:\s*([0-9.]+)", output)
            
            if match:
                score = float(match.group(1))
                if score > BEST_SCORE:
                    print(f"🎉 NEW HIGH SCORE: {score}!")
                    BEST_SCORE = score
                    print("💾 Committing new high score to Git...")
                    subprocess.run(["git", "add", "train.py"], capture_output=True)
                    subprocess.run(["git", "commit", "-m", f"auto-research: improved F1 score to {score:.4f}"], capture_output=True)
                    if score >= 1.0:
                        print("\n🏆 Perfect score of 1.0 achieved! Exiting autonomous loop to prevent token waste.")
                        break
                    feedback = f"Success! The score improved to {score}. Explain your strategy to push the score even higher and provide the new script in a ```python block."
                else:
                    print(f"📉 Score dropped to {score}.")
                    print("⏪ Reverting bad iteration via Git...")
                    subprocess.run(["git", "checkout", "train.py"], capture_output=True)
                    feedback = f"The score dropped to {score}. The current high score is still {BEST_SCORE}. Explain why that approach might have failed, adjust your strategy, and try again. Provide the script in a ```python block."
            else:
                print("⚠️ Could not parse the F1 score.")
                print("⏪ Reverting unparseable code via Git...")
                subprocess.run(["git", "checkout", "train.py"], capture_output=True)
                feedback = f"The script ran but did not print 'Validation F1 Score: [score]'. Here was the output:\n{output}\nFix the print statement. Provide the script in a ```python block."
        
        print(f"\n📊 Tokens: {in_tokens/1000:.1f}k sent, {out_tokens} received. Cost: ${msg_cost:.4f} message, ${session_cost:.4f} session.")
        
        messages.append({"role": "assistant", "content": full_response})
        messages.append({"role": "user", "content": feedback})

if __name__ == "__main__":
    run_loop()