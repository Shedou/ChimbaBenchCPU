//MIT License
//Copyright (c) 2026 Андрей Цымбалов (Chimbal)

void wait_for_exit_key(void) {
#ifdef _WIN32
    DWORD mode;
    if (!GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode)) {
        return; // Выход, если ввод не связан с реальным окном консоли
    }
#else
    if (!isatty(STDIN_FILENO)) {
        return; // Выход, если запуск без терминала (клик, скрипт, </dev/null)
    }
#endif

    printf("\nPress Enter or Escape to exit.\n");
    
    while (1) {
        int key = 0;
        
#ifdef _WIN32
        key = _getch();
        if (key == EOF || key == -1) {
            break;
        }
#else
        struct termios oldt, newt;
        if (tcgetattr(STDIN_FILENO, &oldt) != 0) {
            break;
        }
        newt = oldt;
        newt.c_lflag &= ~(ICANON | ECHO); // Отключаем буферизацию строки и эхо ввода
        tcsetattr(STDIN_FILENO, TCSANOW, &newt);
        
        key = getchar();
        
        tcsetattr(STDIN_FILENO, TCSANOW, &oldt); // Возвращаем настройки терминала назад
        
        if (key == EOF) {
            break;
        }
#endif
        // Проверяем коды клавиш:
        // 13  - Enter (в Windows \r)
        // 10  - Enter (в UNIX \n)
        // 27  - Escape
        if (key == 13 || key == 10 || key == 27) {
            break;
        }
    }
}
