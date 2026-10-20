import numpy as np
import pygame


class KeyboardTeleop:
    def __init__(
        self,
        num_motors: int,
        step_size: float = 0.001,
    ):
        pygame.init()
        self.screen = pygame.display.set_mode((450, 120))
        pygame.display.set_caption("Teleop Window: Keep Focused!")

        self.num_motors = num_motors
        self.step_size = step_size


    def get_action(self):
        # reset_requested = False
        # save_episode = False
        exit_requested = False

        # One-shot UI/system events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                exit_requested = True
        

        # Polled keys for continuous control
        keys = pygame.key.get_pressed()
        # movment of last 3 joints
        motors = np.zeros(self.num_motors)

        if keys[pygame.K_a]: motors[0] = -self.step_size
        if keys[pygame.K_z]: motors[0] = self.step_size
        if keys[pygame.K_q]: motors[1] = -self.step_size
        if keys[pygame.K_s]: motors[1] = self.step_size
        if keys[pygame.K_e]: motors[2] = -self.step_size
        if keys[pygame.K_r]: motors[2] = self.step_size
        if keys[pygame.K_d]: motors[3] = -self.step_size
        if keys[pygame.K_f]: motors[3] = self.step_size

        


        return motors,exit_requested

    def draw_ui(self):
        self.screen.fill((30, 30, 30))
        font = pygame.font.SysFont(None, 22)

        text_ctrl = font.render(
            "M1: A/Z   M2: Q/S   M3: E/R   M4: D/F",
            True,
            (180, 180, 180),
        )

        
        self.screen.blit(text_ctrl, (15, 45))
        pygame.display.flip()

    def close(self):
        pygame.quit()
