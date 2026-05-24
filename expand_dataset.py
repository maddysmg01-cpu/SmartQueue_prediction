import pandas as pd
import random

print("="*60)
print("🏦 BANK DATASET GENERATOR")
print("="*60)

# ============================================
# RULES FOR DATASET GENERATION
# ============================================
"""
RULES:
1. Bank CLOSED only on Sundays or outside 9AM-5PM.
2. Bank OPEN at all other times, including holidays during business hours.
3. Crowd level depends on time and weather when bank is OPEN.
4. Final dataset should contain at least 1000 unique rows.
"""

# ============================================
# CONFIGURATION
# ============================================
days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
weather_types = ['Sunny', 'Cloudy', 'Rainy']
holiday_options = ['Yes', 'No']
minimum_rows = 1000

def is_bank_open(time, day, holiday):
    if day == 'Sun':
        return False
    if time < 9 or time >= 17:
        return False
    return True


def get_crowd_level(time, weather):
    if weather == 'Sunny':
        base = 'High'
    elif weather == 'Cloudy':
        base = 'Medium'
    else:
        base = 'Low'

    if 12 <= time <= 14:
        if base == 'Low':
            return 'Medium'
        return 'High'
    if time in [9, 10, 16]:
        if base == 'High':
            return 'Medium'
        if base == 'Medium':
            return 'Low'
    return base

print("\n📊 Generating dataset rows...")
rows = []
for time in range(24):
    for day in days:
        for weather in weather_types:
            for holiday in holiday_options:
                if is_bank_open(time, day, holiday):
                    status = 'Open'
                    crowd = get_crowd_level(time, weather)
                else:
                    status = 'Closed'
                    crowd = 'Closed'
                rows.append([time, day, weather, holiday, crowd, status])

combined_df = pd.DataFrame(rows, columns=['time', 'day', 'weather', 'holiday', 'crowd', 'status'])
combined_df = combined_df.drop_duplicates().reset_index(drop=True)

if len(combined_df) < minimum_rows:
    raise ValueError(f"Generated dataset has only {len(combined_df)} rows; expected at least {minimum_rows}.")

# Save dataset
combined_df.to_csv('Queue_new.csv', index=False)

print(f"   ✅ Generated {len(combined_df)} unique rows")

# ============================================
# SHOW STATISTICS
# ============================================
print("\n" + "="*60)
print("📊 DATASET STATISTICS")
print("="*60)
print(f"\n📊 Total rows: {len(combined_df)}")
print(f"📊 Columns: {list(combined_df.columns)}")

print(f"\n📊 Status Distribution:")
status_dist = combined_df['status'].value_counts()
for status, count in status_dist.items():
    percentage = count / len(combined_df) * 100
    bar = '█' * int(percentage / 2)
    print(f"   {status:6s}: {count:5d} ({percentage:5.1f}%) {bar}")

print(f"\n📊 Crowd Distribution (Open hours only):")
open_only = combined_df[combined_df['status'] == 'Open']
if len(open_only):
    crowd_dist = open_only['crowd'].value_counts()
    for crowd, count in crowd_dist.items():
        percentage = count / len(open_only) * 100
        bar = '█' * int(percentage / 2)
        print(f"   {crowd:6s}: {count:5d} ({percentage:5.1f}%) {bar}")

print(f"\n📊 Sample rows:")
print(combined_df.head(20).to_string(index=False))


print("\n" + "="*60)
print("📋 SAMPLE OPEN HOURS DATA")
print("="*60)
print(open_only.head(15).to_string(index=False))

print("\n" + "="*60)
print("📋 SAMPLE CLOSED HOURS DATA")
print("="*60)
closed_sample = combined_df[combined_df['status'] == 'Closed'].head(15)
print(closed_sample.to_string(index=False))

# ============================================
# VALIDATION CHECKS
# ============================================
print("\n" + "="*60)
print("🔍 VALIDATION CHECKS")
print("="*60)

# Check 1: No open hours on Sunday
sunday_open = combined_df[(combined_df['day'] == 'Sun') & (combined_df['status'] == 'Open')]
print(f"\n✅ Sunday open hours: {len(sunday_open)} (should be 0)")

# Check 2: Holiday open hours should be allowed during business hours
holiday_open = combined_df[(combined_df['holiday'] == 'Yes') & (combined_df['status'] == 'Open')]
print(f"✅ Holiday open hours: {len(holiday_open)} (should be > 0)")

# Check 3: No open hours outside 9-5
outside_hours = combined_df[(combined_df['time'] < 9) | (combined_df['time'] > 17)]
outside_open = outside_hours[outside_hours['status'] == 'Open']
print(f"✅ Open hours outside 9-5: {len(outside_open)} (should be 0)")

# Check 4: All closed hours have crowd = 'Closed'
closed_crowd_mismatch = combined_df[(combined_df['status'] == 'Closed') & (combined_df['crowd'] != 'Closed')]
print(f"✅ Closed status with wrong crowd: {len(closed_crowd_mismatch)} (should be 0)")

# Check 5: All open hours have crowd in Low/Medium/High
open_crowd_valid = combined_df[(combined_df['status'] == 'Open') & (~combined_df['crowd'].isin(['Low', 'Medium', 'High']))]
print(f"✅ Open status with invalid crowd: {len(open_crowd_valid)} (should be 0)")

# ============================================
# SAVE THE DATASET
# ============================================
combined_df.to_csv("Queue_new.csv", index=False)
print("\n" + "="*60)
print(f"✅ DATASET SAVED: Queue_new.csv")
print(f"📊 Total rows: {len(combined_df)}")
print(f"📊 File size: {len(combined_df)} rows × {len(combined_df.columns)} columns")
print("="*60)

print("\n🎯 Next Steps:")
print("1. Run: python main.py")
print("2. Your model will now use Queue_new.csv with 1000+ rows")