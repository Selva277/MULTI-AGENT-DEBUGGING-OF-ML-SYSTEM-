"""
Base agent class for all inspection agents.
Provides common functionality and interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import time
from schemas.agent_output import AgentOutput


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(self, name: str, role: str, goal: str, backstory: str):
        """
        Initialize base agent.
        
        Args:
            name: Agent name
            role: Agent role description
            goal: Agent goal
            backstory: Agent backstory
        """
        self.name = name
        self.role = role
        self.goal = goal
        self.backstory = backstory
    
    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> AgentOutput:
        """
        Execute agent task.
        
        Args:
            context: Context data from previous agents or user input
        
        Returns:
            AgentOutput with results
        """
        pass
    
    def _create_output(
        self,
        status: str,
        execution_time_ms: float,
        error_message: str = None,
        **kwargs
    ) -> AgentOutput:
        """
        Create standardized agent output.
        
        Args:
            status: 'success' or 'failed'
            execution_time_ms: Execution time in milliseconds
            error_message: Optional error message
            **kwargs: Additional output-specific fields
        
        Returns:
            AgentOutput instance
        """
        output_data = {
            'agent_name': self.name,
            'status': status,
            'execution_time_ms': execution_time_ms,
            'error_message': error_message
        }
        output_data.update(kwargs)
        
        return AgentOutput(**output_data)
    
    def _handle_error(self, error: Exception, start_time: float) -> AgentOutput:
        """
        Handle agent execution error.
        
        Args:
            error: Exception that occurred
            start_time: Task start time
        
        Returns:
            AgentOutput with error information
        """
        execution_time = (time.time() - start_time) * 1000
        
        return self._create_output(
            status='failed',
            execution_time_ms=execution_time,
            error_message=str(error)
        )
    
    def __repr__(self) -> str:
        """String representation of agent."""
        return f"{self.__class__.__name__}(name='{self.name}', role='{self.role}')"