import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

class AIController:
    def __init__(self):
        self.steering_model = None
        self.acceleration_model = None
        self.gear_model = None
        self.scaler = StandardScaler()
        self.is_trained = False

    
        
    def load_telemetry_data(self, csv_file):
        """Load and preprocess telemetry data"""
        data = pd.read_csv(csv_file)
        # Convert string representations to lists
        data['track_edges'] = data['track_edges'].apply(eval)
        data['opponents_data'] = data['opponents_data'].apply(eval)
        return data
        
    def prepare_features(self, data):
        # Track sensors as separate columns
        track_features = pd.DataFrame(data['track_edges'].tolist())
        track_features.columns = [f'track_{i}' for i in range(track_features.shape[1])]

        # Opponent sensors as separate columns
        opponent_features = pd.DataFrame(data['opponents_data'].tolist())
        opponent_features.columns = [f'opponent_{i}' for i in range(opponent_features.shape[1])]

        # Additional features (all must be 1D)
        closest_opponent = opponent_features.min(axis=1)
        opponent_ahead = opponent_features.iloc[:, 8:11].min(axis=1)
        opponent_sides = opponent_features.iloc[:, [6,7,11,12]].min(axis=1)

        features = pd.concat([
            data[['angle', 'trackPos', 'speedX', 'speedY', 'speedZ', 'rpm', 'gear', 'race_position', 'damage', 'distance_raced']],
            track_features,
            opponent_features,
            pd.DataFrame({
                'closest_opponent': closest_opponent,
                'opponent_ahead': opponent_ahead,
                'opponent_sides': opponent_sides,
            })
        ], axis=1)

        return self.scaler.fit_transform(features)
    
    def build_feature_vector(self, angle, trackPos, speedX, speedY, speedZ, rpm, gear, track, opponents, racePos, damage, distRaced):
        # Ensure correct lengths
        track = list(track)[:19]
        opponents = list(opponents)[:36]
        # Extra features
        closest_opponent = min(opponents)
        opponent_ahead = min(opponents[8:11])
        opponent_sides = min([opponents[6], opponents[7], opponents[11], opponents[12]])
        return [
            angle, trackPos, speedX, speedY, speedZ, rpm, gear,
            *track,
            *opponents,
            racePos, damage, distRaced,
            closest_opponent, opponent_ahead, opponent_sides
        ]
        
    def calculate_racing_line(self, track_features):
        """Calculate optimal racing line based on track sensors"""
        left_distances = track_features.iloc[:, :9]
        right_distances = track_features.iloc[:, 10:]
        return (left_distances.values - right_distances.values) / (left_distances.values + right_distances.values)
        
    def train_models(self, csv_file):
        """Train the AI models using collected telemetry data"""
        data = self.load_telemetry_data(csv_file)
        X = self.prepare_features(data)
        
        # Training steering model with opponent awareness
        y_steer = data['angle']  # Using angle as target for steering
        self.steering_model = RandomForestRegressor(n_estimators=100)
        self.steering_model.fit(X, y_steer)
        
        # Training acceleration model with opponent awareness
        y_accel = data['speedX']  # Using speedX as target for acceleration
        self.acceleration_model = RandomForestRegressor(n_estimators=100)
        self.acceleration_model.fit(X, y_accel)
        
        # Training gear model
        y_gear = data['gear']
        self.gear_model = RandomForestRegressor(n_estimators=100)
        self.gear_model.fit(X, y_gear)
    
    def predict_controls(self, state):
            features = self.build_feature_vector(
                state.angle, state.trackPos, state.speedX, state.speedY, state.speedZ, state.rpm, state.gear,
                state.track, state.opponents, state.racePos, state.damage, state.distRaced
            )
            features = self.scaler.transform(features)

            # Prepare opponent features
            opponent_data = np.array(state.opponents)
            closest_opponent = np.min(opponent_data)
            opponent_ahead = np.min(opponent_data[8:11])  # Opponents directly ahead
            opponent_sides = np.min(opponent_data[[6,7,11,12]])  # Opponents on sides

            # Prepare current state features
            current_features = np.array([[
                state.angle,
                state.trackPos,
                state.speedX,
                state.speedY,
                state.speedZ,
                state.rpm,
                *state.track,
                closest_opponent,
                opponent_ahead,
                opponent_sides,
                state.racePos,
                state.damage,
                state.distRaced
            ]])
            current_features = self.scaler.transform(current_features)

            # Predict control values from models
            steering = self.steering_model.predict(current_features)[0]
            acceleration = self.acceleration_model.predict(current_features)[0]
            gear = round(self.gear_model.predict(current_features)[0])

            # === Enhancement 1: Downshift on speed drop ===
            if state.speedX < 40 and gear > 2:
                gear -= 1
            if state.speedX < 20 and gear > 1:
                gear -= 1

            # === Enhancement 2: Accelerate on straight roads ===
            center_track = state.track[9]
            side_deviation = max(state.track[:4] + state.track[15:])
            if center_track > 100 and side_deviation > 50:
                acceleration = min(1.0, acceleration + 0.2)  # push harder on straight road

            # === Enhancement 3: Slow down for curves ===
            upcoming_turn = min(state.track[7:12])  # Look ahead
            if upcoming_turn < 50:
                acceleration *= 0.5  # Slow down early for curve
                if state.speedX > 60:
                    gear = max(1, gear - 1)

            # Adjust for opponent proximity
            if opponent_ahead < 10:
                acceleration *= 0.8
            if opponent_sides < 5:
                steering *= 1.2

            features = self.build_feature_vector(
                state.angle, state.trackPos, state.speedX, state.speedY, state.speedZ, state.rpm, state.gear,
                state.track, state.opponents, state.racePos, state.damage, state.distRaced
            )
            features = self.scaler.transform(features)
            """Predict optimal control values based on current state"""
            # Prepare opponent features
            opponent_data = np.array(state.opponents)
            closest_opponent = np.min(opponent_data)
            opponent_ahead = np.min(opponent_data[8:11])  # Opponents directly ahead
            opponent_sides = np.min(opponent_data[[6,7,11,12]])  # Opponents on sides
            
            # Prepare current state features
            current_features = np.array([[
                state.angle,
                state.trackPos,
                state.speedX,
                state.speedY,
                state.speedZ,
                state.rpm,
                *state.track,  # Track sensor readings
                closest_opponent,
                opponent_ahead,
                opponent_sides,
                state.racePos,
                state.damage,
                state.distRaced
            ]])
            
            current_features = self.scaler.transform(current_features)
            
            # Predict control values
            steering = self.steering_model.predict(current_features)[0]
            acceleration = self.acceleration_model.predict(current_features)[0]
            gear = round(self.gear_model.predict(current_features)[0])

            
            
            # 1) Never stay in neutral
            if gear < 1:
                gear = 1

            # 2) Full throttle on long straights, back off only as curves approach
            front_distances = state.track[7:12]      # five front-facing sensors
            min_front      = min(front_distances)

            if min_front > 100:
                acceleration = 1.0
            else:
                # linearly go from 1.0 at 100m → 0.2 at 0m
                acceleration = max(0.2, min_front / 100.0)

            # 3) Optional: downshift in very sharp curves at speed
            if min_front < 30 and state.speedX > 60:
                gear = max(1, gear - 1)

            # Adjust controls based on opponent proximity
            if opponent_ahead < 10:  # very close ahead
                acceleration *= 0.8
            if opponent_sides < 5:   # very close on sides
                steering *= 1.2

            return steering, acceleration, gear
    
    def load_models(self):
        """Load trained models from files"""
        try:
            with open('models/steering_model.pkl', 'rb') as f:
                self.steering_model = pickle.load(f)
            with open('models/acceleration_model.pkl', 'rb') as f:
                self.acceleration_model = pickle.load(f)
            with open('models/gear_model.pkl', 'rb') as f:
                self.gear_model = pickle.load(f)
            with open('models/scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            self.is_trained = True
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False


class RaceStrategy:
    def __init__(self):
        self.last_lap_time = None
        self.best_lap_time = None
        self.fuel_consumption = None
        self.aggressive_mode = False
    
    def update_strategy(self, state, opponents):
        """Update race strategy based on race situation"""
        # Update lap times
        if state.last_lap_time:
            self.last_lap_time = state.last_lap_time
            if not self.best_lap_time or state.last_lap_time < self.best_lap_time:
                self.best_lap_time = state.last_lap_time
        
        # Adjust aggression based on race position
        if state.racePos > 3 and state.distRaced > 1000:  # Behind and race has started
            self.aggressive_mode = True
        elif state.racePos <= 2:  # Leading or close to lead
            self.aggressive_mode = False
        
        return self.aggressive_mode 

def drive(self, msg):
    self.state.setFromMsg(msg)
    
    if self.training_mode:
        # Enhanced telemetry data collection
        self.record_enhanced_telemetry()
        # Use basic controls during training
        self.steer()
        self.gear()
        self.speed()
    else:
        # Use enhanced AI controller for racing
        steering, acceleration, gear = self.ai_controller.predict_controls(self.state)
        
        # Apply race strategy
        aggressive_mode = self.race_strategy.update_strategy(self.state, self.state.opponents)
        if aggressive_mode:
            acceleration *= 1.2  # More aggressive acceleration
            steering *= 0.9     # More precise steering
        
        # Apply controls with safety limits
        self.control.setSteer(max(min(steering/self.steer_lock, 1.0), -1.0))
        self.control.setAccel(max(min(acceleration/self.max_speed, 1.0), 0.0))
        self.control.setGear(max(min(gear, 6), -1))
    
    return self.control.toMsg() 