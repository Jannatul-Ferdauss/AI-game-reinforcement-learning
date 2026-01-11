import pygame
import math
import copy

from common.game_constants import *
from common.game_state import *
from common.game_controllers import *

# Numeric reward mapping


class AbstractGame:
    __innerState: GameState
    controller: None
    graphics: pygame.Surface

    def __init__(self, ctr) -> None:
        # -------- INIT PYGAME --------
        pygame.init()

        self.__innerState = GameState()
        self.controller = ctr

        self.font = pygame.font.SysFont("consolas", 24, bold=True)
        self.score = 0
        self.crashes = 0

        self.graphics = pygame.display.set_mode((GAME_WIDTH, GAME_HEIGHT))
        pygame.display.set_caption("🚀 Space AI – Reinforcement Learning")
        self.clock = pygame.time.Clock()

        # -------- LOAD & SCALE ASSETS --------
        bg_raw = pygame.image.load("assets/space_bg.jpg").convert()
        self.space_bg = pygame.transform.scale(bg_raw, (GAME_WIDTH, GAME_HEIGHT))

        self.ship_img = pygame.image.load("assets/ship.jpg").convert_alpha()
        self.asteroid_img = pygame.image.load("assets/asteroid.jpg").convert_alpha()
        self.station_img = pygame.image.load("assets/station.jpg").convert_alpha()

        self.ship_img = pygame.transform.scale(self.ship_img, (PLAYER_SIZE, PLAYER_SIZE))
        self.asteroid_img = pygame.transform.scale(self.asteroid_img, (ENEMY_SIZE, ENEMY_SIZE))
        self.station_img = pygame.transform.scale(self.station_img, (GOAL_SIZE, GOAL_SIZE))

    def GetCurrentState(self) -> GameState:
        return copy.deepcopy(self.__innerState)

    def UpdateFrame(self) -> None:
        current_state = self.GetCurrentState()
        action = self.controller.GetAction(current_state)
        observation = self.__innerState.Update(action)
        
        # Update score based on observations
        if observation == GameObservation.Reached_Goal:
            self.score += 1
            print(f"✅ Goal reached! Score: {self.score}")
        elif observation == GameObservation.Enemy_Attacked:
            self.crashes += 1
            print(f"💥 Crashed! Total crashes: {self.crashes}")


    def DrawFrame(self) -> None:
        # -------- BACKGROUND --------
        self.graphics.blit(self.space_bg, (0, 0))

        # -------- SCORE DISPLAY (with background for better visibility) --------
        score_text = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        crash_text = self.font.render(f"Crashes: {self.crashes}", True, (255, 100, 100))
        
        # Draw semi-transparent background for text
        score_bg = pygame.Surface((200, 70))
        score_bg.set_alpha(150)
        score_bg.fill((0, 0, 0))
        self.graphics.blit(score_bg, (5, 5))
        
        self.graphics.blit(score_text, (10, 10))
        self.graphics.blit(crash_text, (10, 40))

        # -------- GOAL (SPACE STATION) --------
        goal = self.__innerState.GoalLocation

        pygame.draw.circle(
            self.graphics,
            (255, 255, 0),
            (goal.x + GOAL_SIZE // 2, goal.y + GOAL_SIZE // 2),
            GOAL_SIZE,
            2
        )

        self.graphics.blit(self.station_img, (goal.x, goal.y))

        # -------- PLAYER (SPACESHIP) --------
        player = self.__innerState.PlayerEntity.entity
        vel = self.__innerState.PlayerEntity.velocity

        angle = 0
        if vel.x != 0 or vel.y != 0:
            angle = math.degrees(math.atan2(-vel.y, vel.x))

        rotated_ship = pygame.transform.rotate(self.ship_img, angle)
        ship_rect = rotated_ship.get_rect(center=(player.x + PLAYER_SIZE // 2, player.y + PLAYER_SIZE // 2))

        # Player glow (helps visibility)
        pygame.draw.circle(self.graphics, (0, 255, 255), ship_rect.center, PLAYER_SIZE, 2)
        self.graphics.blit(rotated_ship, ship_rect.topleft)

        # -------- ENEMIES (ASTEROIDS) --------
        for enemy in self.__innerState.EnemyCollection:
            e = enemy.entity
            self.graphics.blit(self.asteroid_img, (e.x, e.y))
            pygame.draw.rect(
                self.graphics,
                (255, 80, 80),
                pygame.Rect(e.x, e.y, ENEMY_SIZE, ENEMY_SIZE),
                1
            )

        pygame.display.update()

    def Delay(self) -> None:
        self.clock.tick(FPS)


# ---------------- MAIN PROGRAM ----------------

if __name__ == "__main__":
    print("🚀 Welcome to Space AI – Reinforcement Learning Game 🚀\n")
    print("1. Run game on AI model")
    print("2. Play manually using keyboard")

    x = input("Enter your choice: ")

    if x[0] == "2":
        my_game = AbstractGame(KeyboardController())
    else:
        ai_controller = AIController()
        print("\n🧠 AI controller initialized!")
        print("Training model...")
        ai_controller.TrainModel()
        print("✅ Training completed!")

        print("\nEvaluating model...")
        result = ai_controller.EvaluateModel()
        print(f"Evaluation Results → Crashed: {result[0]} | Reached Station: {result[1]}")

        if input("Watch AI play the space game? (y/n): ").lower()[0] != "y":
            exit()

        my_game = AbstractGame(ai_controller)

    # -------- GAME LOOP --------
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        my_game.DrawFrame()
        my_game.UpdateFrame()
        my_game.Delay()

    pygame.quit()