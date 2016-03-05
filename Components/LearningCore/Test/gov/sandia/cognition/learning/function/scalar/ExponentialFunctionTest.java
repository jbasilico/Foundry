/*
 * File:            ExponentialFunctionTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.scalar;

import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link ExponentialFunction}.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class ExponentialFunctionTest
{
    
    protected Random random = new Random(138373);
        
    /**
     * Creates a new test.
     */
    public ExponentialFunctionTest()
    {
        super();
    }

    /**
     * Test of constructors of class ExponentialFunction.
     */
    @Test
    public void testConstructors()
    {
        ExponentialFunction instance = new ExponentialFunction();
        assertNotNull(instance);
    }

    /**
     * Test of evaluate method, of class ExponentialFunction.
     */
    @Test
    public void testEvaluate()
    {
        ExponentialFunction instance = new ExponentialFunction();
        assertEquals(1.0, instance.evaluate(0.0), 0.0);
        assertEquals(Math.E, instance.evaluate(1.0), 0.0);
        
        for (int i = 0; i < 10; i++)
        {
            double x = this.random.nextDouble() * 100;
            assertEquals(Math.exp(x), instance.evaluate(x), 0.0);
        }
    }

    /**
     * Test of differentiate method, of class ExponentialFunction.
     */
    @Test
    public void testDifferentiate()
    {
        ExponentialFunction instance = new ExponentialFunction();        
        assertEquals(1.0, instance.differentiate(0.0), 0.0);
        assertEquals(Math.E, instance.differentiate(1.0), 0.0);
        
        for (int i = 0; i < 10; i++)
        {
            double x = this.random.nextDouble() * 100;
            assertEquals(Math.exp(x), instance.differentiate(x), 0.0);
        }
    }
    
}
