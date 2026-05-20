import subprocess
import os
import re
from anthropic import Anthropic
from dotenv import load_dotenv

# Configuration
PYTHON_EXEC = "/opt/miniconda3/envs/myenv/bin/python" 
ITERATIONS = 10
BEST_SCORE = 0.223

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
        {"role": "user", "content": f"""
            The current Validation Score is {BEST_SCORE}. We are no longer using F1 Score. You are being graded on a custom Cost-Matrix metric that heavily penalizes False Positives.

            Here is the exact scoring logic you MUST implement for your threshold tuning loop:
            ```python
            W_TN = 1.0  # Reward for keeping a real user
            W_TP = 5.0  # Reward for catching a bot
            W_FP = 5.0  # Massive penalty for flagging a real user
            W_FN = 1.0  # Penalty for missing a bot

            # Inside your threshold sweep (0.1 to 0.9):
            # tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            # --- ANTI-QUIET-QUITTING LOCK ---
            # If the model catches 0 bots, it fails completely.
            # if tp == 0:
            #     custom_score = 0.0
            # else:
            #     utility = (W_TN * tn) + (W_TP * tp) - (W_FP * fp) - (W_FN * fn)
            #     max_possible_utility = (W_TN * (tn + fp)) + (W_TP * (tp + fn))
            #     custom_score = max(0.0, utility / max_possible_utility)
            ```

            Your goal is to find the threshold that maximizes custom_score.
            CRITICAL ML RULES:
                1.	DO NOT drop 'ip_address', 'referrer_url', or 'page_url'.
                2.	You MUST encode these high-cardinality columns using TargetEncoder or count/frequency encoding.
                3.	DO NOT use LightGBM's native categorical_feature argument and DO NOT use OneHotEncoder. Explicitly convert them to numerics.
                4.	Keep your advanced behavioral ratio features.
                5. Restrict your threshold tuning sweep strictly between 0.10 and 0.90. Do not allow thresholds above 0.90.
                6. Your probabilities are too low, causing the model to guess all 0s. You MUST aggressively use class balancing (e.g., scale_pos_weight = 3.0 or 4.0) so your predicted probabilities actually reach high values.
            Print the detailed evaluation report (Precision, Recall, TNR, FPR, Confusion Matrix), and end the script by printing exactly: "Validation Score: [score]". Output ONLY the complete Python script inside a single ```python block. Do not write any explanations.
        """}]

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
                2. DO NOT drop 'ip_address', 'referrer_url', or 'page_url'. Use TargetEncoder.
                3. You MUST explicitly encode all remaining string/object columns using `LabelEncoder` or `TargetEncoder`, and cast the entire DataFrame to float or int BEFORE passing it to LightGBM.

                Output ONLY the complete Python script inside a single ```python block. DO NOT write explanations or your thought process.
            """
        else:
            print(output.strip())
            match = re.search(r"Validation Score:\s*([0-9.]+)", output)
            
            if match:
                score = float(match.group(1))
                if score > BEST_SCORE:
                    print(f"🎉 NEW HIGH SCORE: {score}!")
                    BEST_SCORE = score
                    print("💾 Committing new high score to Git...")
                    subprocess.run(["git", "add", "train.py"], capture_output=True)
                    subprocess.run(["git", "commit", "-m", f"auto-research: improved score to {score:.4f}"], capture_output=True)
                    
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
                        4. Do not use SMOTE. Do not drop 'ip_address', 'referrer_url', or 'page_url'.
                        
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

                        CRITICAL ML CORRECTION INSTRUCTIONS:
                        1. You are doing the bare minimum (catching 1 or 2 bots) because your features lack separation. You MUST engineer GroupBy aggregations. For example, group by `ip_address` or `device_ip_reputation` and calculate the `mean` and `std` of `click_duration` and `keystrokes_detected`. Bots have low variance; humans have high variance.
                        2. Switch your algorithm from LightGBM to `CatBoostClassifier`. CatBoost natively handles high-cardinality categories brilliantly. Pass your categorical column names directly into CatBoost's `cat_features` argument. You no longer need TargetEncoder.
                        3. Keep the Custom Score math and the `tp == 0` lock exactly as they are.

                        Output ONLY the complete Python script inside a single ```python block. Do not write any introductory text.
                    """
            else:
                print("⚠️ Could not parse the score.")
                print("⏪ Reverting unparseable code via Git...")
                subprocess.run(["git", "checkout", "train.py"], capture_output=True)
                feedback = f"The script ran but did not print 'Validation Score: [score]'. Here was the output:\n{output}\nFix the print statement. Provide the script in a ```python block."
        
        print(f"\n📊 Tokens: {in_tokens/1000:.1f}k sent, {out_tokens} received. Cost: ${msg_cost:.4f} message, ${session_cost:.4f} session.")
        
        messages.append({"role": "assistant", "content": full_response})
        messages.append({"role": "user", "content": feedback})

if __name__ == "__main__":
    run_loop()