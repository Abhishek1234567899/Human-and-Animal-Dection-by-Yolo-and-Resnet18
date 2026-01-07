import os
try:
    os.rename('README (2).md', 'README.md')
    print('Renamed successfully')
except Exception as e:
    print(f'Error: {e}')
