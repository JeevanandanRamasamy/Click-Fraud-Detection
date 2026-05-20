import subprocess
import os
import re
from anthropic import Anthropic
from dotenv import load_dotenv

# Configuration
PYTHON_EXEC = "/opt/miniconda3/envs/myenv/bin/python" 
ITERATIONS = 10
BEST_SCORE = 0.4094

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
        {"role": "user", "content": f"The current F1 score is {BEST_SCORE}. The model is failing to separate the classes because it lacks contextual signal. You must bring back the high-cardinality categorical columns to fix this.\n\nHere is your new strategy:\n1. DO NOT drop 'ip_address', 'referrer_url', or 'page_url'. Keep them.\n2. You MUST encode these high-cardinality columns using `TargetEncoder` or count/frequency encoding. Do NOT use OneHotEncoder for them, and do NOT use LightGBM's native categorical_feature argument.\n3. Engineer aggregation features (e.g., 'how many clicks came from this ip_address').\n4. Maintain a strict Precision floor during threshold tuning (Precision >= 0.40) to avoid false positive collapses.\n\nPrint the detailed evaluation report before printing the final Validation F1 Score. Output ONLY the complete Python script inside a single ```python block."}
    ]

    for i in range(1, ITERATIONS + 1):
        print(f"\n{'='*50}\n--- Starting Iteration {i}/{ITERATIONS} ---\n{'='*50}")
        
        print("🤖 Agent is thinking...")
        response = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=5000,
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
            
            feedback = f"""
                The script crashed with this error:
                {error}

                CRITICAL RULES FOR YOUR FIX:
                1. DO NOT use the `categorical_feature` argument in `model.fit()`. LightGBM is crashing because pandas is secretly reverting your categorical columns back to 'object' (string) types.
                2. Explicitly drop 'ip_address', 'referrer_url', and 'page_url'. Do not use a dynamic cardinality filter to do this; drop them by name.
                3. You MUST explicitly encode all remaining string/object columns using `LabelEncoder` or `TargetEncoder`, and cast the entire DataFrame to float or int BEFORE passing it to LightGBM.

                Output ONLY the complete Python script inside a single ```python block. DO NOT write explanations or your thought process.
            """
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
                    
                    # Winning feedback with next steps
                    feedback = f"""
                        Success! The score improved to {score}. Here is the evaluation report: 
                        {output}
                        
                        STRATEGY FOR NEXT ITERATION:
                        1. Analyze the Confusion Matrix above. 
                        2. If Precision is low or False Positive Rate is high, you are being too aggressive. Tune down `scale_pos_weight` or enforce a strict Precision Floor during threshold tuning.
                        3. If Recall is low, you are missing fraud. Focus on engineering better interaction features (like velocity or ratios).
                        4. Do not use SMOTE Drop 'ip_address', 'referrer_url', and 'page_url'.
                        
                        Output ONLY the complete Python script inside a single ```python block.
                    """
                else:
                    print(f"📉 Score dropped to {score}.")
                    print("⏪ Reverting bad iteration via Git...")
                    subprocess.run(["git", "checkout", "train.py"], capture_output=True)
                    
                    # Losing feedback with critical correction instructions
                    feedback = f"""
                        The score dropped to {score}. The current high score to beat is still {BEST_SCORE}. 
                        Here is why this iteration failed:
                        {output}

                        CRITICAL CORRECTION INSTRUCTIONS:
                        1. Read your Confusion Matrix. Did you collapse into False Positives? If so, you over-weighted the positive class. Reduce `scale_pos_weight` and raise your probability threshold.
                        2. If your Precision is below 0.40, your model is practically useless in production. You MUST add a loop that filters thresholds to ensure Precision >= 0.40 before selecting the best F1.
                        3. Keep explicit categorical encodings (LabelEncoder/TargetEncoder). Do NOT use LightGBM's categorical_feature argument.

                        Adjust your math and try again. Output ONLY the complete Python script inside a single ```python block.
                    """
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