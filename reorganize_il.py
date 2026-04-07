"""
IL Directory Reorganization Script
 reorganizes IL directory into a cleaner structure
"""
import os
import shutil
import sys

def create_directory_structure():
    """Create new directory structure"""
    dirs = [
        'IL/core',           # Core modules (env, utils, config)
        'IL/models',         # Model architectures (GNN, Pointer, Unified)
        'IL/training',       # Training scripts (BC, DAgger, PPO)
        'IL/evaluation',     # Evaluation scripts
        'IL/data_collection', # Data collection (GA expert)
        'IL/tests',          # Test scripts
        'IL/legacy',         # Old/deprecated code
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        # Create __init__.py for each package
        init_file = os.path.join(d, '__init__.py')
        if not os.path.exists(init_file):
            with open(init_file, 'w') as f:
                f.write('')
    
    print("Directory structure created")

def move_files():
    """Move files to new locations"""
    
    # Core modules
    core_files = ['config.py', 'environment.py', 'utils.py', 'feature_extractor.py']
    for f in core_files:
        src = f'IL/{f}'
        dst = f'IL/core/{f}'
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved {src} -> {dst}")
    
    # Model architectures
    model_files = [
        'graph_builder.py',
        'pointer_network.py', 
        'unified_model.py',
        'network.py',        # Legacy
        'network_gnn.py'     # Legacy
    ]
    for f in model_files:
        src = f'IL/{f}'
        dst = f'IL/models/{f}'
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved {src} -> {dst}")
    
    # Training scripts
    training_files = [
        'train_unified.py',
        'train/train.py',
        'train/train_gnn.py',
        'train/train_dagger.py'
    ]
    for f in training_files:
        src = f'IL/{f}'
        dst = f'IL/training/{os.path.basename(f)}'
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved {src} -> {dst}")
    
    # Evaluation scripts
    eval_files = [
        'eval_unified.py',
        'eval/test.py'
    ]
    for f in eval_files:
        src = f'IL/{f}'
        dst = f'IL/evaluation/{os.path.basename(f)}'
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved {src} -> {dst}")
    
    # Data collection
    data_files = ['data/collect.py']
    for f in data_files:
        src = f'IL/{f}'
        dst = f'IL/data_collection/{os.path.basename(f)}'
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved {src} -> {dst}")
    
    # Test scripts
    test_files = [
        'test_graph.py',
        'test_pointer.py',
        'test_dagger.py',
        'test_bugfixes.py'
    ]
    for f in test_files:
        src = f'IL/{f}'
        dst = f'IL/tests/{f}'
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"Moved {src} -> {dst}")
    
    print("Files moved")

def update_imports():
    """Update import statements in moved files"""
    
    # Define import mappings
    import_mappings = {
        'from config import': 'from core.config import',
        'from environment import': 'from core.environment import',
        'from utils import': 'from core.utils import',
        'from feature_extractor import': 'from core.feature_extractor import',
        
        'from graph_builder import': 'from models.graph_builder import',
        'from pointer_network import': 'from models.pointer_network import',
        'from unified_model import': 'from models.unified_model import',
        'from network import': 'from models.network import',
        'from network_gnn import': 'from models.network_gnn import',
    }
    
    # Files to update
    files_to_update = []
    for root, dirs, files in os.walk('IL'):
        # Skip __pycache__ and data directories
        if '__pycache__' in root or 'data' in root or 'models' in root or 'visualizations' in root:
            continue
        for f in files:
            if f.endswith('.py'):
                files_to_update.append(os.path.join(root, f))
    
    for filepath in files_to_update:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original_content = content
            
            # Update imports
            for old_import, new_import in import_mappings.items():
                content = content.replace(old_import, new_import)
            
            # Add parent directory to path if needed
            if 'sys.path.insert' not in content and 'import sys' in content:
                # Already has sys.path handling
                pass
            elif 'import sys' not in content:
                # Add sys import and path manipulation
                content = 'import sys\nimport os\n' + content
            
            if content != original_content:
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"Updated imports in {filepath}")
        except Exception as e:
            print(f"Error updating {filepath}: {e}")
    
    print("Imports updated")

def main():
    """Main function"""
    print("="*70)
    print("IL Directory Reorganization")
    print("="*70)
    
    # Change to project root
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    print("\nStep 1: Creating directory structure...")
    create_directory_structure()
    
    print("\nStep 2: Moving files...")
    move_files()
    
    print("\nStep 3: Updating imports...")
    update_imports()
    
    print("\n" + "="*70)
    print("Reorganization complete!")
    print("="*70)
    print("\nNew structure:")
    print("  IL/core/           - Core modules")
    print("  IL/models/         - Model architectures")
    print("  IL/training/       - Training scripts")
    print("  IL/evaluation/     - Evaluation scripts")
    print("  IL/data_collection/ - Data collection")
    print("  IL/tests/          - Test scripts")
    print("  IL/legacy/         - Old code")
    print("="*70)

if __name__ == '__main__':
    main()
